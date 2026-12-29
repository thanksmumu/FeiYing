"""Stream compact actions to the browser and invalidate pending work on updates.
A completed episode indicates a DONE directive, independent of task verification.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .cdp_browser import ActionExecResult, CdpStreamBrowser
from .model_client import BaseStreamClient
from .protocol import Directive, IncrementalLineParser, SYSTEM_PROMPT_COMPACT, format_obs_header
from .sash_memory import SashMemoryManager
from .sash_v3 import WebSashV3
from .web_recovery import WebRecovery
from .stream_control import InterruptibleStream, StreamInterrupted


def detect_action_cycle(
    recent_sigs: List[str],
    recent_diffs: Optional[List[float]] = None,
) -> int:
    """Detect repeating 1-, 2-, or 3-step action oscillation loops.

    Returns cycle length `k` (1, 2, or 3) when a loop is detected, else 0.
    Tolerates normal consecutive `SCROLL` pagination while the viewport is still
    changing (`visual_diff >= 0.015`); flags repeated non-scroll actions or
    multi-step `A -> B -> A -> B` oscillations immediately.
    """
    if len(recent_sigs) < 2:
        return 0
    if recent_sigs[-1] == recent_sigs[-2]:
        is_pure_scroll = all(part.strip().startswith("scroll ") for part in recent_sigs[-1].split("|"))
        if not is_pure_scroll:
            return 1
        stuck_scroll = bool(recent_diffs) and recent_diffs[-1] < 0.015
        if stuck_scroll or (len(recent_sigs) >= 4 and len(set(recent_sigs[-4:])) == 1):
            return 1
    for k in (2, 3):
        if len(recent_sigs) >= 2 * k and recent_sigs[-k:] == recent_sigs[-2 * k : -k]:
            return k
    return 0


@dataclass
class TurnTelemetry:
    step: int
    t_observe_ms: float
    t_ttft_ms: float
    t_first_action_ms: float
    t_dispatch_total_ms: float
    t_settle_ms: float
    t_turn_total_ms: float
    actions_executed: int
    stale_aborted: bool
    stale_reason: str
    sawtooth_flushed: bool
    output_chars: int
    est_output_tokens: int
    capture_source: str
    notes: List[str] = field(default_factory=list)
    had_think: bool = False
    raw_output: str = ""
    # v0.2 ChronotopeGym 4-clock & real-time stream fields
    t_obs_ready_s: float = 0.0
    t_decision_commit_s: float = 0.0
    t_action_arrival_s: float = 0.0
    obs_to_action_ms: float = 0.0
    dom_mode: str = "full"
    loading: bool = False
    visual_diff: float = 1.0
    interrupted_by_user: bool = False
    interrupt_text: str = ""
    interrupt_ack_ms: float = 0.0
    # v0.3 KV-cache usage, rollover prefill, cycle detection, and frame freshness
    frame_fresh: bool = True
    cycle_detected: int = 0
    t_prefill_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    recovery: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    mode: str  # "stream_cua" | "legacy_turn_based"
    task_goal: str
    success: bool
    final_answer: str
    total_wall_ms: float
    total_model_calls: int
    total_actions: int
    total_est_tokens: int
    stale_aborts: int
    sash_prefix_hit_rate: float
    naive_prefix_hit_rate: float
    turns: List[TurnTelemetry] = field(default_factory=list)
    user_interrupts_handled: int = 0
    recorded_stream_path: Optional[str] = None
    cycles_detected: int = 0
    prefill_count: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0


class StreamCuaRunner:
    """Runs either the new Streaming + SASH Harness or a Legacy Turn-by-Turn baseline."""

    def __init__(
        self,
        browser: CdpStreamBrowser,
        model: BaseStreamClient,
        system_prompt: str = SYSTEM_PROMPT_COMPACT,
        max_steps: int = 20,
        max_lower_turns: int = 6,
        enable_streaming_dispatch: bool = True,
        enable_freshness_guard: bool = True,
        enable_change_gated_wait: bool = True,
        enable_dom_delta: bool = True,
        max_chunk_actions: int = 3,
        disallow_done_after_action: bool = True,
        legacy_fixed_sleep_ms: float = 900.0,
        legacy_force_screenshot: bool = False,
        legacy_naive_evict_images: bool = False,
        record_stream_path: Optional[str] = None,
        enable_cycle_detection: bool = True,
        enable_prefill_on_rollover: Union[bool, str] = "auto",
        max_tokens: int = 192,
        fast_action_settle: bool = True,
        sash_v3: bool = True,
        enable_recovery: bool = False,
    ) -> None:
        if sash_v3 and legacy_naive_evict_images:
            raise ValueError("Set sash_v3=False when using legacy_naive_evict_images")
        self.sash_v3 = sash_v3
        self.enable_recovery = enable_recovery
        self.browser = browser
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_lower_turns = max_lower_turns
        self.enable_streaming_dispatch = enable_streaming_dispatch
        self.enable_freshness_guard = enable_freshness_guard
        self.enable_change_gated_wait = enable_change_gated_wait
        self.enable_dom_delta = enable_dom_delta
        self.max_chunk_actions = max(1, int(max_chunk_actions))
        self.disallow_done_after_action = disallow_done_after_action
        self.legacy_fixed_sleep_ms = legacy_fixed_sleep_ms
        self.legacy_force_screenshot = legacy_force_screenshot
        self.legacy_naive_evict_images = legacy_naive_evict_images
        self.record_stream_path = record_stream_path
        self.enable_cycle_detection = enable_cycle_detection
        self.enable_prefill_on_rollover = enable_prefill_on_rollover
        self.max_tokens = max(64, int(max_tokens))
        self.fast_action_settle = bool(fast_action_settle)

    def _should_prefill_on_rollover(self) -> bool:
        if not self.enable_streaming_dispatch:
            return False
        if isinstance(self.enable_prefill_on_rollover, bool):
            return self.enable_prefill_on_rollover
        return bool(getattr(self.model, "is_local_endpoint", False))

    async def run(
        self,
        task_goal: str,
        start_url: Optional[str] = None,
        interrupt_queue: Optional[asyncio.Queue] = None,
    ) -> EpisodeResult:
        ep_t0 = time.perf_counter()
        if start_url:
            await self.browser.goto(start_url)

        memory_cls = WebSashV3 if self.sash_v3 else SashMemoryManager
        memory = memory_cls(
            system_prompt=self.system_prompt,
            task_goal=task_goal,
            max_lower_turns=self.max_lower_turns,
        )

        record_fh = None
        frames_dir: Optional[Path] = None
        if self.record_stream_path:
            rec_path = Path(self.record_stream_path)
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            frames_dir = rec_path.parent / f"{rec_path.stem}_frames"
            if rec_path.exists():
                raise FileExistsError(rec_path)
            frames_dir.mkdir(parents=True, exist_ok=False)
            record_fh = rec_path.open("x", encoding="utf-8")

        recovery = WebRecovery() if self.enable_recovery else None
        turns: List[TurnTelemetry] = []
        final_answer = ""
        done = False
        total_actions = 0
        total_stale_aborts = 0
        total_user_interrupts = 0
        total_cycles_detected = 0
        total_prefills = 0
        pending_notice: Optional[str] = None
        pending_interrupt_text: Optional[str] = None
        pending_interrupt_t_s: Optional[float] = None
        force_full_next_dom = True
        last_mutating_action_ms: Optional[float] = None
        recent_action_sigs: List[str] = []
        recent_visual_diffs: List[float] = []
        prefill_task: Optional[asyncio.Task] = None

        async def _harvest_prefill(wait: bool = False) -> float:
            nonlocal prefill_task, total_prefills
            if prefill_task is None:
                return 0.0
            if not prefill_task.done():
                if not wait:
                    return 0.0
                try:
                    await asyncio.wait_for(asyncio.shield(prefill_task), timeout=0.3)
                except Exception:
                    return 0.0
            t_pf = 0.0
            try:
                t_pf = float(prefill_task.result() or 0.0)
                total_prefills += 1
            except Exception:
                t_pf = 0.0
            finally:
                prefill_task = None
            return t_pf

        def _interrupt_fields(item: Any) -> Tuple[float, str]:
            if isinstance(item, tuple) and len(item) == 2:
                return float(item[0]), str(item[1])
            return time.perf_counter(), str(item)

        try:
            for step_idx in range(1, self.max_steps + 1):
                turn_t0 = time.perf_counter()

                # 1. Observe (CDP screencast memory read + post-action fresh_after check)
                verify_cycle = bool(recovery and recovery.period)
                obs = await self.browser.observe(
                    force_legacy_screenshot=self.legacy_force_screenshot or verify_cycle,
                    use_dom_delta=self.enable_dom_delta and self.enable_streaming_dispatch,
                    force_full_dom=force_full_next_dom or verify_cycle,
                    fresh_after_ms=last_mutating_action_ms if self.enable_streaming_dispatch else None,
                )
                force_full_next_dom = False
                last_mutating_action_ms = None
                t_observe_ms = obs.capture_ms
                t_obs_ready_s = time.perf_counter() - ep_t0

                if not obs.frame_fresh:
                    stale_warn = (
                        "Post-action screenshot could not be confirmed fresh (compositor lagged). "
                        "Do NOT blindly repeat toggle clicks (checkbox/submit/play); WAIT or inspect DOM first."
                    )
                    pending_notice = f"{pending_notice} | {stale_warn}" if pending_notice else stale_warn

                obs_header = format_obs_header(
                    step_idx,
                    obs.url,
                    t_rel_s=t_obs_ready_s,
                    loading=obs.loading,
                    visual_diff=obs.visual_diff,
                    has_modal=obs.has_modal,
                    dom_mode=obs.dom_mode,
                )

                # Include every event received during observation, without
                # overwriting an interrupt that preempted the previous turn.
                cur_int_text = pending_interrupt_text
                cur_int_t_s = pending_interrupt_t_s
                pending_interrupt_text = None
                pending_interrupt_t_s = None
                if interrupt_queue is not None:
                    while not interrupt_queue.empty():
                        when, text = _interrupt_fields(interrupt_queue.get_nowait())
                        interrupt_queue.task_done()
                        total_user_interrupts += 1
                        if cur_int_text is None:
                            cur_int_t_s = max(0.0, when - ep_t0)
                            cur_int_text = text
                        else:
                            cur_int_text += f"\n[USER_INTERRUPT t={max(0.0, when - ep_t0):.2f}s] {text}"

                recovery_notice = recovery.observe(obs, cur_int_text is not None) if recovery else ""
                recovery_log = {}
                if recovery:
                    recovery_log = dict(triggered=bool(recovery_notice), blocked=False,
                                        proposed=[], period=recovery.period, fresh_check=verify_cycle)
                    if cur_int_text is not None:
                        recent_action_sigs.clear()
                        recent_visual_diffs.clear()
                    if (cur_int_text is not None or recovery_notice) and (pending_notice or "").startswith("[LOOP_DETECTED"):
                        pending_notice = None
                    if recovery_notice:
                        pending_notice = " ".join(filter(None, (pending_notice, recovery_notice)))

                # 2. Build multimodal prompt via strictly-alternating Pinned SASH
                messages = memory.build_messages(
                    current_url=obs.url,
                    current_image_b64=obs.b64,
                    dom_summary=obs.dom_summary,
                    extra_notice=pending_notice,
                    t_rel_s=t_obs_ready_s,
                    loading=obs.loading,
                    visual_diff=obs.visual_diff,
                    has_modal=obs.has_modal,
                    dom_mode=obs.dom_mode,
                    pending_user_interrupt=cur_int_text,
                    pending_user_interrupt_t_s=cur_int_t_s,
                )
                displayed_step = memory.recalled_step if self.sash_v3 else None
                pending_notice = None
                if self.legacy_naive_evict_images and len(messages) > 5:
                    # Simulates legacy per-turn image pruning that mutates an earlier user turn every step
                    messages[3] = {"role": "user", "content": f"[evicted_img_step_{step_idx}]"}

                # Harvest any finished background rollover prefill before streaming
                if prefill_task is not None and prefill_task.done():
                    await _harvest_prefill(wait=False)

                # 3. Stream from model & dispatch line-by-line AS TOKENS ARRIVE
                parser = IncrementalLineParser()
                raw_chunks: List[str] = []
                exec_results: List[ActionExecResult] = []
                notes: List[str] = []
                had_think = False
                t_first_tok: Optional[float] = None
                t_first_decision: Optional[float] = None
                t_first_action_done: Optional[float] = None
                t_dispatch_total_ms = 0.0
                stale_aborted = False
                stale_reason = ""
                user_preempted = False
                preempt_text = ""
                preempt_ack_ms = 0.0
                deferred_actions: List[Directive] = []
                last_action_fp = obs.fingerprint

                model_t0 = time.perf_counter()

                async def _dispatch_one(d: Directive) -> None:
                    nonlocal t_first_decision, t_first_action_done, t_dispatch_total_ms
                    nonlocal stale_aborted, stale_reason, done, final_answer
                    nonlocal last_mutating_action_ms

                    if stale_aborted or done:
                        return
                    stream.poll()

                    if t_first_decision is None:
                        t_first_decision = time.perf_counter()
                    if d.kind == "DONE":
                        if self.disallow_done_after_action and any(
                            r.ok and r.directive.kind != "DONE" for r in exec_results
                        ):
                            # Never allow blind DONE in the same turn right after mutating the page!
                            stale_aborted = True
                            stale_reason = "deferred_done_after_action"
                            return
                        done = True
                        final_answer = d.text or ""
                        await self.browser.update_hud("DONE", final_answer[:72])
                        exec_results.append(
                            ActionExecResult(ok=True, directive=d, message="done", dispatch_ms=0.0)
                        )
                        if t_first_action_done is None:
                            t_first_action_done = time.perf_counter()
                        return

                    # Hard cap on chunk actions per turn (prevents zero-shot blind 9-step hallucination)
                    prior_acts = sum(1 for r in exec_results if r.ok and r.directive.kind != "DONE")
                    if prior_acts >= self.max_chunk_actions:
                        stale_aborted = True
                        stale_reason = f"max_chunk_actions_reached ({self.max_chunk_actions})"
                        return

                    # Skydive-style Freshness Guard before action #2, #3, ... in a chunk!
                    if self.enable_freshness_guard and (exec_results or recovery_notice):
                        # Recovery buffers the batch; also verify before its first dispatch.
                        if exec_results:
                            await asyncio.sleep(0.03)
                        is_fresh, reason = await self.browser.check_freshness(
                            turn_start_url=obs.url,
                            turn_start_had_modal=obs.has_modal,
                            prev_action_fp=last_action_fp,
                        )
                        if not is_fresh:
                            stale_aborted = True
                            stale_reason = reason
                            await self.browser.update_hud(
                                f"Step {step_idx} · FRESHNESS ABORT",
                                f"Cancelled stale {d.raw} ({reason})",
                                badge="FRESHNESS GUARD",
                            )
                            exec_results.append(
                                ActionExecResult(
                                    ok=False,
                                    directive=d,
                                    message=f"ABORTED_STALE: {reason}",
                                    dispatch_ms=0.0,
                                    stale_aborted=True,
                                    stale_reason=reason,
                                )
                            )
                            return

                    await self.browser.update_hud(
                        f"Step {step_idx} · Streaming Exec ({obs.capture_ms:.1f}ms frame)",
                        d.compact_str()[:70],
                    )
                    # The freshness check and HUD update can both yield.
                    stream.poll()
                    if d.kind not in ("WAIT", "DONE"):
                        last_mutating_action_ms = time.perf_counter() * 1000.0
                    if d.kind == "WAIT" and interrupt_queue is not None:
                        wait_start = time.perf_counter()
                        await stream.pause((d.amount or 300) / 1000)
                        res = ActionExecResult(True, d, f"waited {d.amount or 300}ms",
                                               (time.perf_counter() - wait_start) * 1000)
                    else:
                        res = await self.browser.execute_directive(d)
                    exec_results.append(res)
                    if not res.ok:
                        stale_aborted = True
                        stale_reason = "execution_failed"
                    t_dispatch_total_ms += res.dispatch_ms
                    if t_first_action_done is None:
                        t_first_action_done = time.perf_counter()

                async def _consume(directives: List[Directive]) -> None:
                    nonlocal had_think, stale_aborted, stale_reason
                    for d in directives:
                        if d.kind == "INVALID":
                            stale_aborted = True
                            stale_reason = "invalid_directive"
                            break
                        if d.kind == "THINK":
                            had_think = True
                        elif d.kind == "NOTE" and d.text:
                            notes.append(d.text)
                        elif d.is_action:
                            if self.enable_streaming_dispatch and not recovery_notice:
                                await _dispatch_one(d)
                                if stale_aborted or done:
                                    break
                            else:
                                deferred_actions.append(d)

                source = self.model.stream_chat(messages, max_tokens=self.max_tokens)
                try:
                    async with InterruptibleStream(source, interrupt_queue) as stream:
                        async for chunk in stream:
                            if t_first_tok is None:
                                t_first_tok = time.perf_counter()
                            raw_chunks.append(chunk)
                            await _consume(parser.feed(chunk))
                            if stale_aborted:
                                break
                        else:
                            # Never flush a partial line on preemption or abort.
                            await _consume(parser.flush())
                            if recovery_notice and not stale_aborted:
                                stream.poll()
                                recovery_log["proposed"] = [d.raw for d in deferred_actions]
                                # Compare only actions that could reach the page in this batch.
                                executable = []
                                for candidate in deferred_actions[:self.max_chunk_actions]:
                                    if candidate.kind == "DONE":
                                        break
                                    executable.append(candidate)
                                if recovery.reject(executable):
                                    recovery_log["blocked"] = True
                                    deferred_actions.clear()
                                    notes.clear()  # no outcome to promote to durable state
                            for d in deferred_actions:
                                await _dispatch_one(d)
                                if stale_aborted or done:
                                    break
                except StreamInterrupted as interrupt:
                    int_ts, preempt_text = _interrupt_fields(interrupt.item)
                    user_preempted = True
                    done, final_answer = False, ""
                    preempt_ack_ms = (time.perf_counter() - int_ts) * 1000.0
                    total_user_interrupts += 1
                    pending_interrupt_t_s = max(0.0, int_ts - ep_t0)
                    pending_interrupt_text = preempt_text
                    await self.browser.update_hud(
                        f"Step {step_idx} · STREAM PREEMPT ({preempt_ack_ms:.1f}ms)",
                        preempt_text[:68],
                        badge="PREEMPTED",
                    )

                raw_output = "".join(raw_chunks).strip()
                t_ttft_ms = ((t_first_tok - model_t0) * 1000.0) if t_first_tok else 0.0
                t_first_action_ms = (
                    ((t_first_action_done - turn_t0) * 1000.0) if t_first_action_done else 0.0
                )
                t_decision_commit_s = (t_first_decision - ep_t0) if t_first_decision else t_obs_ready_s
                t_action_arrival_s = (t_first_action_done - ep_t0) if t_first_action_done else t_obs_ready_s
                obs_to_action_ms = max(0.0, (t_action_arrival_s - t_obs_ready_s) * 1000.0)
                prompt_tokens = getattr(self.model, "last_prompt_tokens", None)
                cached_tokens = getattr(self.model, "last_cached_tokens", None)

                executed_cnt = sum(1 for r in exec_results if r.ok and r.directive.kind != "DONE")
                total_actions += executed_cnt
                if stale_aborted:
                    total_stale_aborts += 1
                    pending_notice = (
                        f"Action chunk aborted mid-flight ({stale_reason}). "
                        "Inspect the new screen before continuing."
                    )

                if recovery:
                    if user_preempted or done:
                        recovery.reset()
                    else:
                        recovery.record(obs, exec_results)

                # 1/2/3-step oscillation cycle detection (inspired by MiniSkydive `_detect_cycle`)
                cycle_len = 0
                if self.enable_cycle_detection and not done and not user_preempted:
                    gui_acts = [
                        r.directive.compact_str().lower()
                        for r in exec_results
                        if r.ok and r.directive.kind not in ("DONE", "WAIT")
                    ]
                    if gui_acts:
                        recent_action_sigs.append("|".join(gui_acts))
                        recent_visual_diffs.append(obs.visual_diff)
                        if len(recent_action_sigs) > 8:
                            recent_action_sigs = recent_action_sigs[-8:]
                            recent_visual_diffs = recent_visual_diffs[-8:]
                        cycle_len = detect_action_cycle(recent_action_sigs, recent_visual_diffs)
                        if cycle_len > 0:
                            total_cycles_detected += 1
                            force_full_next_dom = True
                            loop_seq = " -> ".join(recent_action_sigs[-cycle_len:])
                            loop_msg = (
                                f"[LOOP_DETECTED cycle={cycle_len}] Repeated action pattern ({loop_seq}). "
                                "Use THINK: to reassess and pick a different target or strategy."
                            )
                            pending_notice = f"{pending_notice} | {loop_msg}" if pending_notice else loop_msg
                            recent_action_sigs.clear()
                            recent_visual_diffs.clear()

                recall = (memory.recall_step(raw_output) if self.sash_v3
                          and not (exec_results or stale_aborted or user_preempted) else None)
                if recovery_log.get("blocked"):
                    feedback = "Replay withheld before dispatch. No page action was taken."
                elif recall is not None:
                    feedback = f"Requested historical screen s{recall}"
                elif exec_results:
                    feedback = "; ".join(f"{r.directive.kind}:{r.message}" for r in exec_results)
                elif user_preempted:
                    feedback = "preempted_by_user"
                else:
                    feedback = (
                        f"INVALID_OR_INCOMPLETE_DIRECTIVE ({raw_output[:40]!r}): "
                        "include target ref or args, e.g. CLICK e4 or TYPE e4 \"text\"."
                    )
                    force_full_next_dom = True
                # Never store truncated partial directives from a mid-stream user preemption
                # or bare 1-word malformed outputs into Lower Sash history.
                if recovery_log.get("blocked"):
                    stored_asst = "(repeated batch withheld)"
                elif user_preempted:
                    stored_asst = "(interrupted mid-stream by user)"
                elif stale_aborted:
                    stored_asst = "\n".join(r.directive.raw for r in exec_results if r.ok) or "(action aborted)"
                elif not exec_results:
                    stored_asst = "(invalid incomplete line; must include ref/args)"
                elif raw_output.strip().upper() == "WAIT":
                    stored_asst = "WAIT 300"
                else:
                    stored_asst = raw_output if raw_output else "(no output)"

                receipt = {}
                if self.sash_v3:
                    receipt = dict(results=exec_results, interrupted=user_preempted,
                                   abort=stale_reason, recall=recall)
                    if recall is not None:
                        stored_asst = raw_output
                    elif user_preempted:
                        sent = [r.directive.raw for r in exec_results if r.ok]
                        stored_asst = "\n".join(sent + ["(interrupted mid-stream by user)"])

                # Record turn BEFORE settle wait so if a Sawtooth Flush fires, background
                # `prefill_cache()` warms the rebuilt prefix IN PARALLEL with browser settle!
                flushed = memory.record_turn(
                    url=obs.url,
                    image_b64=obs.b64,
                    dom_digest=obs.dom_summary,
                    assistant_text=stored_asst,
                    exec_feedback=feedback,
                    notes=notes,
                    had_think=had_think,
                    obs_header=obs_header,
                    user_interrupt=cur_int_text,
                    user_interrupt_t_s=cur_int_t_s,
                    **receipt,
                )

                t_prefill_ms = 0.0
                if flushed:
                    # The previous DOM disappeared with the lower visual window.
                    force_full_next_dom = True
                if flushed and not done and not user_preempted and self._should_prefill_on_rollover():
                    if prefill_task is not None and not prefill_task.done():
                        prefill_task.cancel()
                        try:
                            await prefill_task
                        except (asyncio.CancelledError, Exception):
                            pass
                    prefill_task = asyncio.create_task(
                        self.model.prefill_cache(memory.build_prefix_messages())
                    )

                # 4. Settle wait (Change-Gated vs legacy fixed sleep; overlaps with rollover prefill!)
                t_settle_ms = 0.0
                if not done and not user_preempted and exec_results:
                    if self.enable_change_gated_wait:
                        wake = {"updates": interrupt_queue} if interrupt_queue is not None else {}
                        sync_only = self.fast_action_settle and all(
                            r.directive.kind in ("TYPE", "SELECT", "SCROLL") for r in exec_results
                        )
                        if sync_only:
                            _, t_settle_ms = await self.browser.wait_change_gated(
                                obs.fingerprint, settle_quiet_ms=30.0, max_wait_ms=80.0, **wake
                            )
                        else:
                            _, t_settle_ms = await self.browser.wait_change_gated(obs.fingerprint, **wake)
                    else:
                        t_s0 = time.perf_counter()
                        await asyncio.sleep(self.legacy_fixed_sleep_ms / 1000.0)
                        t_settle_ms = (time.perf_counter() - t_s0) * 1000.0

                if prefill_task is not None and prefill_task.done():
                    t_prefill_ms = await _harvest_prefill(wait=False)

                t_turn_total_ms = (time.perf_counter() - turn_t0) * 1000.0

                if record_fh is not None and frames_dir is not None:
                    frame_file = frames_dir / f"step_{step_idx:03d}.jpg"
                    frame_file.write_bytes(obs.jpeg_bytes)
                    rec_obj = {
                        "step": step_idx,
                        "task_goal": task_goal,
                        "recovery_enabled": self.enable_recovery,
                        "obs_header": obs_header,
                        "url": obs.url,
                        "frame_path": frame_file.relative_to(rec_path.parent).as_posix(),
                        "coord_space": self.browser.coord_space,
                        "actions_ok": all(r.ok for r in exec_results) and bool(exec_results),
                        "dom_mode": obs.dom_mode,
                        "dom_summary": obs.dom_summary,
                        "loading": obs.loading,
                        "has_modal": obs.has_modal,
                        "visual_diff": round(obs.visual_diff, 4),
                        "user_interrupt": cur_int_text,
                        "user_interrupt_t_s": cur_int_t_s,
                        "assistant_output": raw_output,
                        "exec_feedback": feedback,
                        "stale_aborted": stale_aborted,
                        "stale_reason": stale_reason,
                        "preempted_by_user": user_preempted,
                        "clocks": {
                            "t_obs_ready_s": round(t_obs_ready_s, 4),
                            "t_decision_commit_s": round(t_decision_commit_s, 4),
                            "t_action_arrival_s": round(t_action_arrival_s, 4),
                            "obs_to_action_ms": round(obs_to_action_ms, 2),
                            "t_observe_ms": round(t_observe_ms, 2),
                            "t_ttft_ms": round(t_ttft_ms, 2),
                            "t_settle_ms": round(t_settle_ms, 2),
                            "interrupt_ack_ms": round(preempt_ack_ms, 2),
                        },
                        "frame_fresh": obs.frame_fresh,
                        "cycle_detected": cycle_len,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "t_prefill_ms": round(t_prefill_ms, 2),
                    }
                    if recovery:
                        rec_obj["recovery"] = recovery_log
                    if self.sash_v3:
                        rec_obj.update(
                            sash_version="web-v3", max_lower_turns=self.max_lower_turns,
                            displayed_history_step=displayed_step, recall_requested=recall,
                            has_drafts=memory.has_drafts, rolled=flushed,
                            receipts=[dict(raw=r.directive.raw, ok=r.ok,
                                           stale_aborted=r.stale_aborted, message=r.message)
                                      for r in exec_results],
                        )
                    record_fh.write(json.dumps(rec_obj, ensure_ascii=False) + "\n")
                    record_fh.flush()

                turns.append(
                    TurnTelemetry(
                        step=step_idx,
                        t_observe_ms=t_observe_ms,
                        t_ttft_ms=t_ttft_ms,
                        t_first_action_ms=t_first_action_ms,
                        t_dispatch_total_ms=t_dispatch_total_ms,
                        t_settle_ms=t_settle_ms,
                        t_turn_total_ms=t_turn_total_ms,
                        actions_executed=executed_cnt,
                        stale_aborted=stale_aborted,
                        stale_reason=stale_reason,
                        sawtooth_flushed=flushed,
                        output_chars=len(raw_output),
                        est_output_tokens=max(1, len(raw_output) // 4),
                        capture_source=obs.source,
                        notes=notes,
                        had_think=had_think,
                        raw_output=raw_output,
                        t_obs_ready_s=t_obs_ready_s,
                        t_decision_commit_s=t_decision_commit_s,
                        t_action_arrival_s=t_action_arrival_s,
                        obs_to_action_ms=obs_to_action_ms,
                        dom_mode=obs.dom_mode,
                        loading=obs.loading,
                        visual_diff=obs.visual_diff,
                        interrupted_by_user=user_preempted,
                        interrupt_text=preempt_text,
                        interrupt_ack_ms=preempt_ack_ms,
                        frame_fresh=obs.frame_fresh,
                        cycle_detected=cycle_len,
                        t_prefill_ms=t_prefill_ms,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        recovery=recovery_log,
                    )
                )

                if done:
                    break
        finally:
            if prefill_task is not None:
                if prefill_task.done():
                    await _harvest_prefill(wait=False)
                else:
                    prefill_task.cancel()
                    try:
                        await prefill_task
                    except (asyncio.CancelledError, Exception):
                        pass
            if record_fh is not None:
                record_fh.close()

        total_wall_ms = (time.perf_counter() - ep_t0) * 1000.0
        mode = "stream_cua" if self.enable_streaming_dispatch else "legacy_turn_based"
        return EpisodeResult(
            mode=mode,
            task_goal=task_goal,
            success=done,
            final_answer=final_answer,
            total_wall_ms=total_wall_ms,
            total_model_calls=len(turns),
            total_actions=total_actions,
            total_est_tokens=sum(t.est_output_tokens for t in turns),
            stale_aborts=total_stale_aborts,
            sash_prefix_hit_rate=memory.metrics.sash_prefix_hit_rate,
            naive_prefix_hit_rate=memory.metrics.naive_prefix_hit_rate,
            turns=turns,
            user_interrupts_handled=total_user_interrupts,
            recorded_stream_path=self.record_stream_path,
            cycles_detected=total_cycles_detected,
            prefill_count=total_prefills,
            total_prompt_tokens=sum(t.prompt_tokens or 0 for t in turns),
            total_cached_tokens=sum(t.cached_tokens or 0 for t in turns),
        )
