"""Sliding-And-Sawtooth Hybrid memory (SASH), inspired by Lumine 2.

Within a block, append observations without modifying prior messages. At rollover,
promote deduplicated notes or a short action trace and the latest goal override.
Prefix statistics measure message identity, not server-side KV cache hits.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .protocol import format_obs_header

GOAL_ACK_TEXT = "Understood."
UPPER_ACK_TEXT = "Working memory noted."


@dataclass
class UpperEpisode:
    step_range: Tuple[int, int]
    url: str
    notes: List[str]
    summary: str


@dataclass
class LowerTurn:
    step: int
    url: str
    image_b64: str
    dom_digest: str
    assistant_text: str
    exec_feedback: str
    had_think: bool
    notes: List[str] = field(default_factory=list)
    obs_header: str = ""
    user_interrupt: Optional[str] = None
    user_interrupt_t_s: Optional[float] = None
    rendered_obs_text: str = ""


@dataclass
class PrefixCacheMetrics:
    total_turns: int = 0
    prefix_preserved_turns: int = 0
    sawtooth_flushes: int = 0
    naive_sliding_preserved_turns: int = 0  # counterfactual comparison if naive max_images=4 were used

    @property
    def sash_prefix_hit_rate(self) -> float:
        # Turn 1 is always cold; measure turns >= 2
        warm = max(1, self.total_turns - 1)
        return self.prefix_preserved_turns / warm if self.total_turns > 1 else 0.0

    @property
    def naive_prefix_hit_rate(self) -> float:
        warm = max(1, self.total_turns - 1)
        return self.naive_sliding_preserved_turns / warm if self.total_turns > 1 else 0.0


class SashMemoryManager:
    """Maintains an append-only Lower Sash + sliding Upper Sash for prefix-cache stability."""

    def __init__(
        self,
        system_prompt: str,
        task_goal: str,
        max_lower_turns: int = 6,
        max_upper_episodes: int = 12,
        force_checkpoint_after_fast: int = 10,
        naive_compare_window: int = 4,
    ) -> None:
        self.system_prompt = system_prompt
        self.task_goal = task_goal
        self.max_lower_turns = max_lower_turns
        self.max_upper_episodes = max_upper_episodes
        self.force_checkpoint_after_fast = force_checkpoint_after_fast
        self.naive_compare_window = naive_compare_window

        self.upper: List[UpperEpisode] = []
        self.lower: List[LowerTurn] = []
        self.consecutive_fast_turns: int = 0
        self.total_steps: int = 0
        self._pending_goal_override: Optional[Tuple[float, str]] = None
        self._active_goal_override: Optional[Tuple[float, str]] = None
        self._last_exec_feedback: Optional[str] = None
        self._last_built_obs_text: str = ""
        self._last_built_step: int = -1

        self._last_msg_hashes: List[str] = []
        self.metrics = PrefixCacheMetrics()

    def needs_checkpoint_hint(self) -> bool:
        return self.consecutive_fast_turns >= self.force_checkpoint_after_fast

    def _upper_memory_block(self) -> str:
        if not self.upper:
            return ""
        lines = ["[Long-Term Working Memory (Upper Sash)]"]
        for ep in self.upper:
            s0, s1 = ep.step_range
            facts = "; ".join(ep.notes) if ep.notes else ep.summary
            lines.append(f"- Steps {s0}-{s1} ({ep.url}): {facts}")
        return "\n".join(lines)

    def build_prefix_messages(self) -> List[Dict[str, Any]]:
        """Build the strictly alternating pinned prefix (Msg 0..2, or Msg 0..4 with Upper Sash).

        Also passed directly to `model.prefill_cache()` right after a Sawtooth Flush
        to warm SGLang/vLLM RadixCache while the browser settles.
        """
        goal_block = f"Task: {self.task_goal}"
        if self._active_goal_override is not None:
            ov_t, ov_txt = self._active_goal_override
            goal_block = (
                f"ACTIVE GOAL (UPDATED BY USER AT t={ov_t:.2f}s — SUPERSEDES ALL EARLIER INSTRUCTIONS):\n"
                f"{ov_txt}\n\n"
                f"(Superseded earlier task for context only: {self.task_goal})"
            )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": goal_block},
            {"role": "assistant", "content": GOAL_ACK_TEXT},
        ]
        upper_txt = self._upper_memory_block()
        if upper_txt:
            messages.append({"role": "user", "content": upper_txt})
            messages.append({"role": "assistant", "content": UPPER_ACK_TEXT})
        return messages

    def build_messages(
        self,
        current_url: str,
        current_image_b64: str,
        dom_summary: str,
        extra_notice: Optional[str] = None,
        *,
        t_rel_s: Optional[float] = None,
        loading: bool = False,
        visual_diff: Optional[float] = None,
        has_modal: bool = False,
        dom_mode: str = "full",
        pending_user_interrupt: Optional[str] = None,
        pending_user_interrupt_t_s: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Build OpenAI-compatible multimodal chat messages preserving exact Pinned Prefix.

        Strictly alternating `system -> user -> assistant -> ... -> user` layout
        (required for deterministic Qwen3.5 / SGLang RadixCache tokenization):
        - Msg 0 (system): IMMUTABLE system prompt (never evicted)
        - Msg 1-2 (user/assistant): Block-local pinned Task Goal + ACK
        - Msg 3-4 (user/assistant, optional): Upper Sash working memory + ACK (only updated on flush)
        - Msg 5..k: Append-only Lower Sash `(user obs, assistant reply)` pairs with verbatim
          `rendered_obs_text` (0 mutations across the entire sawtooth cycle!).
        """
        messages = self.build_prefix_messages()

        # Append-only Lower Sash turns (byte-identical across turns within a sawtooth cycle!)
        for lt in self.lower:
            if lt.rendered_obs_text:
                turn_txt = lt.rendered_obs_text
            else:
                hdr = lt.obs_header or format_obs_header(lt.step, lt.url)
                turn_txt = f"{hdr}\n{lt.dom_digest}"
                if lt.user_interrupt:
                    it_tag = (
                        f"[USER_INTERRUPT t={lt.user_interrupt_t_s:.2f}s]"
                        if lt.user_interrupt_t_s is not None
                        else "[USER_INTERRUPT]"
                    )
                    turn_txt += f"\n{it_tag} {lt.user_interrupt}"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": turn_txt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{lt.image_b64}"},
                        },
                    ],
                }
            )
            messages.append({"role": "assistant", "content": lt.assistant_text})

        # Current observation appended strictly at the tail (folding previous `[PrevExec]` feedback
        # inside this user turn to preserve strict user/assistant alternation!)
        next_step = self.total_steps + 1
        cur_header = format_obs_header(
            next_step,
            current_url,
            t_rel_s=t_rel_s,
            loading=loading,
            visual_diff=visual_diff,
            has_modal=has_modal,
            dom_mode=dom_mode,
        )
        prefix_exec = f"[PrevExec] {self._last_exec_feedback}\n" if self._last_exec_feedback else ""
        obs_text = f"{prefix_exec}{cur_header}\n{dom_summary}"
        if pending_user_interrupt:
            it_tag = (
                f"[USER_INTERRUPT t={pending_user_interrupt_t_s:.2f}s]"
                if pending_user_interrupt_t_s is not None
                else "[USER_INTERRUPT]"
            )
            obs_text += f"\n{it_tag} {pending_user_interrupt}"
        if extra_notice:
            obs_text += f"\n[Notice] {extra_notice}"
        if self.needs_checkpoint_hint():
            obs_text += (
                "\n[Checkpoint] You have taken several fast steps. "
                "Briefly verify progress with NOTE: or THINK: before continuing."
            )

        self._last_built_obs_text = obs_text
        self._last_built_step = next_step

        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": obs_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{current_image_b64}"},
                    },
                ],
            }
        )

        self._record_prefix_stats(messages)
        return messages

    def _hash_msg(self, msg: Dict[str, Any]) -> str:
        raw = repr(msg).encode("utf-8", errors="ignore")
        return hashlib.sha1(raw).hexdigest()[:16]

    def _record_prefix_stats(self, messages: List[Dict[str, Any]]) -> None:
        cur_hashes = [self._hash_msg(m) for m in messages]
        self.metrics.total_turns += 1
        if self._last_msg_hashes:
            # Strict prefix match: every prior message hash matches verbatim!
            prev_len = len(self._last_msg_hashes)
            if len(cur_hashes) >= prev_len and cur_hashes[:prev_len] == self._last_msg_hashes:
                self.metrics.prefix_preserved_turns += 1
            # Counterfactual naive sliding window (max_images=4): once total_steps >= 4,
            # dropping oldest image mutates an earlier message every single step!
            if self.total_steps < self.naive_compare_window:
                self.metrics.naive_sliding_preserved_turns += 1
        self._last_msg_hashes = cur_hashes

    def record_turn(
        self,
        url: str,
        image_b64: str,
        dom_digest: str,
        assistant_text: str,
        exec_feedback: str,
        notes: List[str],
        had_think: bool,
        *,
        obs_header: str = "",
        user_interrupt: Optional[str] = None,
        user_interrupt_t_s: Optional[float] = None,
    ) -> bool:
        """Record a completed turn. Returns True if a Sawtooth Flush occurred."""
        self.total_steps += 1
        if had_think or notes:
            self.consecutive_fast_turns = 0
        else:
            self.consecutive_fast_turns += 1

        if user_interrupt:
            self._pending_goal_override = (
                user_interrupt_t_s if user_interrupt_t_s is not None else float(self.total_steps),
                user_interrupt,
            )

        rendered_txt = (
            self._last_built_obs_text
            if self._last_built_step == self.total_steps and self._last_built_obs_text
            else ""
        )
        self._last_exec_feedback = exec_feedback or None

        self.lower.append(
            LowerTurn(
                step=self.total_steps,
                url=url,
                image_b64=image_b64,
                dom_digest=dom_digest,
                assistant_text=assistant_text,
                exec_feedback=exec_feedback,
                had_think=had_think,
                notes=list(notes),
                obs_header=obs_header,
                user_interrupt=user_interrupt,
                user_interrupt_t_s=user_interrupt_t_s,
                rendered_obs_text=rendered_txt,
            )
        )

        # Sawtooth flush ONLY when Lower Sash hits capacity
        if len(self.lower) >= self.max_lower_turns:
            self.flush_sawtooth()
            return True
        return False

    def flush_sawtooth(self) -> None:
        """Promote notes or recent actions to Upper Sash and reset Lower Sash."""
        if not self.lower:
            return
        step_start = self.lower[0].step
        step_end = self.lower[-1].step
        last_url = self.lower[-1].url

        promoted_notes: List[str] = []
        for lt in self.lower:
            for n in lt.notes:
                if n and n not in promoted_notes:
                    promoted_notes.append(n)

        if not promoted_notes:
            # Fallback compact action trace if no explicit NOTE was written
            actions = [
                line.strip()
                for lt in self.lower
                for line in lt.assistant_text.splitlines()
                if line.strip() and not line.strip().upper().startswith("THINK:")
            ]
            summary = " -> ".join(actions[-4:]) if actions else "navigated"
        else:
            summary = "; ".join(promoted_notes)

        self.upper.append(
            UpperEpisode(
                step_range=(step_start, step_end),
                url=last_url,
                notes=promoted_notes,
                summary=summary,
            )
        )
        if len(self.upper) > self.max_upper_episodes:
            self.upper = self.upper[-self.max_upper_episodes :]

        # Promote any mid-task user intent override into the Pinned Active Goal
        # during the next prefix rebuild.
        if self._pending_goal_override is not None:
            self._active_goal_override = self._pending_goal_override

        self.lower.clear()
        self.metrics.sawtooth_flushes += 1
