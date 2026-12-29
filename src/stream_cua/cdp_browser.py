"""Playwright driver with a CDP frame cache, visual change detection and DOM deltas.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from playwright.async_api import Browser, BrowserContext, CDPSession, Page, Playwright, async_playwright

from .protocol import Directive


def _default_chrome_executable() -> Optional[str]:
    env_path = os.environ.get("CHROME_EXECUTABLE_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    if platform.system() == "Darwin":
        mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        if os.path.exists(mac_chrome):
            return mac_chrome
    for cand in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if os.path.exists(cand):
            return cand
    return None


def normalize_shortcut(raw_key: str) -> str:
    """Convert the keyboard protocol to Playwright modifier/key names."""
    aliases = {
        "ctrl": "Control", "control": "Control", "cmd": "Meta", "command": "Meta",
        "meta": "Meta", "alt": "Alt", "option": "Alt", "shift": "Shift",
        "esc": "Escape", "escape": "Escape", "enter": "Enter", "return": "Enter",
        "backspace": "Backspace", "tab": "Tab", "space": "Space", "delete": "Delete",
        "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
        "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft",
        "arrowright": "ArrowRight", "home": "Home", "end": "End",
        "pageup": "PageUp", "pagedown": "PageDown", "insert": "Insert",
    }
    return "+".join(aliases.get(k.strip().lower(), k.strip()) for k in raw_key.split("+"))


def is_closing_shortcut(normalized: str) -> bool:
    return normalized.lower() in {"control+w", "meta+w", "control+q", "meta+q", "alt+f4"}


def _frame_fingerprint(jpeg_bytes: bytes) -> bytes:
    """Tiny 32x20 grayscale thumbnail (640 bytes) for sub-ms frame diffing."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("L").resize((32, 20), Image.Resampling.BILINEAR)
    return img.tobytes()


def _frame_diff_ratio(fp_a: Optional[bytes], fp_b: Optional[bytes]) -> float:
    """Mean normalized L1 pixel difference in [0.0, 1.0] between two fingerprints."""
    if not fp_a or not fp_b or len(fp_a) != len(fp_b):
        return 1.0
    total = 0
    for a, b in zip(fp_a, fp_b):
        d = a - b
        total += d if d >= 0 else -d
    return total / (255.0 * len(fp_a))


@dataclass
class FrameSnapshot:
    jpeg_bytes: bytes
    b64: str
    fingerprint: bytes
    timestamp_ms: float
    frame_seq: int
    url: str
    dom_refs: List[Dict[str, Any]] = field(default_factory=list)
    dom_summary: str = ""
    dom_mode: str = "full"  # "full" | "delta"
    has_modal: bool = False
    loading: bool = False
    network_inflight: int = 0
    visual_diff: float = 1.0
    capture_ms: float = 0.0
    source: str = "screencast"  # "screencast" | "cdp_capture" | "cdp_fresh_capture" | "screencast_stale" | "legacy_screenshot"
    frame_fresh: bool = True


@dataclass
class ActionExecResult:
    ok: bool
    directive: Directive
    message: str
    dispatch_ms: float
    stale_aborted: bool = False
    stale_reason: str = ""


_DOM_EXTRACT_JS = r"""
() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const selector = [
    'a[href]', 'button', 'input', 'textarea', 'select',
    '[role="button"]', '[role="link"]', '[role="tab"]',
    '[role="menuitem"]', '[role="checkbox"]', '[onclick]'
  ].join(',');

  // Detect active modal/dialog overlays for freshness guard
  const modals = Array.from(document.querySelectorAll(
    '[role="dialog"], [aria-modal="true"], dialog[open], .modal.open, .modal.show, [data-modal-open="true"]'
  )).filter(el => {
    const st = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity) > 0.05 && r.width > 40 && r.height > 40;
  });

  // Clear stale refs from hidden tabs/modals before assigning fresh e1..eN
  document.querySelectorAll('[data-scua-ref]').forEach(el => el.removeAttribute('data-scua-ref'));

  const nodes = Array.from(document.querySelectorAll(selector)).filter(el => !el.closest('#scua-hud-root'));
  const out = [];
  let idx = 0;

  for (const el of nodes) {
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;

    idx += 1;
    const ref = 'e' + idx;
    el.setAttribute('data-scua-ref', ref);

    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const typ = el.getAttribute('type') || '';
    let label = (
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.innerText ||
      (typ === 'password' ? '' : el.value) ||
      el.getAttribute('title') ||
      ''
    ).replace(/\s+/g, ' ').trim().slice(0, 48);

    const cx = Math.round(r.left + r.width / 2);
    const cy = Math.round(r.top + r.height / 2);
    out.push({
      ref,
      tag: typ ? `${tag}:${typ}` : (role ? `${tag}[${role}]` : tag),
      label,
      x: cx,
      y: cy,
      in_modal: modals.some(m => m.contains(el)),
    });
    if (out.length >= 60) break;
  }

  // Detect active loading indicators / busy overlays
  const busyNodes = Array.from(document.querySelectorAll(
    '[aria-busy="true"], [role="progressbar"], .loading-overlay, .scua-chaos-loading, [data-loading="true"]'
  )).filter(el => {
    const st = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity) > 0.05 && r.width > 12 && r.height > 12;
  });

  // Extract concise visible page text snippet for grounding & verification
  const title = document.title || '';
  const scrollY = Math.round(window.scrollY || 0);
  const maxScroll = Math.max(0, Math.round((document.documentElement.scrollHeight || vh) - vh));
  const docLoading = document.readyState !== 'complete';

  return {
    title,
    url: window.location.href,
    scrollY,
    maxScroll,
    hasModal: modals.length > 0,
    modalIds: modals.map(m => m.id || m.className || 'dialog'),
    domLoading: docLoading || busyNodes.length > 0,
    refs: out,
  };
}
"""


class VisualChangeGate:
    """Shared CDP observation barrier. Subclasses supply the latest 32x20 thumbnail."""
    _latest_fp: Optional[bytes]

    @staticmethod
    def postdates_action(frame_ms: float, fresh_after_ms: Optional[float]) -> bool:
        return fresh_after_ms is None or frame_ms > fresh_after_ms

    async def wait_change_gated(
        self,
        prev_fp: bytes,
        min_diff: float = 0.004,
        settle_quiet_ms: float = 70.0,
        max_wait_ms: float = 350.0,
        wake_event: Optional[asyncio.Event] = None,
        updates: Optional[asyncio.Queue] = None,
    ) -> Tuple[bool, float]:
        """Change-gated wait: returns as soon as the frame changes and settles.

        Replaces fixed 1000-2000ms sleeps in legacy harnesses.
        Returns `(changed, elapsed_ms)`.
        """
        t0 = time.perf_counter()
        changed = False
        last_change_t = t0
        last_fp = prev_fp

        while True:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cur_fp = self._latest_fp
            if cur_fp is not None:
                if _frame_diff_ratio(cur_fp, last_fp) >= min_diff:
                    changed = True
                    last_fp = cur_fp
                    last_change_t = time.perf_counter()
            if changed and ((time.perf_counter() - last_change_t) * 1000.0 >= settle_quiet_ms):
                return True, (time.perf_counter() - t0) * 1000.0
            if updates is not None and not updates.empty():
                return changed, elapsed_ms
            if elapsed_ms >= max_wait_ms or (wake_event is not None and wake_event.is_set()):
                return changed, elapsed_ms
            await asyncio.sleep(0.015)


class CdpStreamBrowser(VisualChangeGate):
    """Async Playwright browser backed by live CDP Screencast push frames."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 800,
        headless: bool = True,
        jpeg_quality: int = 75,
        executable_path: Optional[str] = None,
        enable_hud: bool = False,
        coord_space: str = "norm1000",  # "norm1000" ([0..1000] normalized) | "viewport" (legacy raw pixels)
        include_dom: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.headless = headless
        self.jpeg_quality = jpeg_quality
        self.executable_path = executable_path or _default_chrome_executable()
        self.enable_hud = enable_hud
        self.coord_space = coord_space
        self.include_dom = include_dom

        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self._cdp: Optional[CDPSession] = None

        self._latest_jpeg: Optional[bytes] = None
        self._latest_b64: Optional[str] = None
        self._latest_fp: Optional[bytes] = None
        self._latest_ts_ms: float = 0.0
        self._frame_seq: int = 0
        self._frame_event = asyncio.Event()
        self._ref_map: Dict[str, Dict[str, Any]] = {}
        self._screencast_active = False
        self._network_inflight: int = 0
        self._prev_obs_fp: Optional[bytes] = None
        self._prev_obs_url: str = ""
        self._prev_obs_loading: bool = False
        self._prev_obs_has_modal: bool = False
        self._prev_obs_refs: Dict[str, Tuple[str, str, int, int, bool]] = {}

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        args = [
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-dev-shm-usage",
        ]
        launch_kwargs: Dict[str, Any] = {
            "headless": self.headless,
            "args": args,
        }
        if self.executable_path:
            launch_kwargs["executable_path"] = self.executable_path

        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        self._context = await self._browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
            accept_downloads=False,
        )
        self.page = await self._context.new_page()
        self.page.on("framenavigated", self._on_frame_navigated)
        self.page.on("request", self._on_request)
        self.page.on("requestfinished", self._on_request_done)
        self.page.on("requestfailed", self._on_request_done)
        self._cdp = await self._context.new_cdp_session(self.page)
        self._cdp.on("Page.screencastFrame", self._on_screencast_frame)

        await self._cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": self.jpeg_quality,
                "maxWidth": self.width,
                "maxHeight": self.height,
                "everyNthFrame": 1,
            },
        )
        self._screencast_active = True

    def _on_request(self, _req: Any) -> None:
        self._network_inflight += 1

    def _on_request_done(self, _req: Any) -> None:
        self._network_inflight = max(0, self._network_inflight - 1)

    def _on_frame_navigated(self, frame: Any) -> None:
        """Invalidate cached screencast frame whenever the main frame navigates."""
        if self.page is not None and frame == self.page.main_frame:
            self._latest_jpeg = None
            self._latest_b64 = None
            self._latest_fp = None
            self._prev_obs_fp = None
            self._ref_map = {}
            self._prev_obs_url = ""
            self._prev_obs_refs = {}
            self._frame_event.clear()

    def _on_screencast_frame(self, params: Dict[str, Any]) -> None:
        """Non-blocking CDP push callback: ack immediately & update latest frame."""
        session_id = params.get("sessionId")
        data_b64 = params.get("data", "")
        if session_id is not None and self._cdp is not None:
            asyncio.create_task(self._safe_ack(session_id))
        if not data_b64:
            return
        try:
            raw = base64.b64decode(data_b64)
            fp = _frame_fingerprint(raw)
        except Exception:
            return
        self._latest_jpeg = raw
        self._latest_b64 = data_b64
        self._latest_fp = fp
        self._latest_ts_ms = time.perf_counter() * 1000.0
        self._frame_seq += 1
        self._frame_event.set()

    async def _safe_ack(self, session_id: int) -> None:
        try:
            if self._cdp is not None and self._screencast_active:
                await self._cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except Exception:
            pass

    async def close(self) -> None:
        self._screencast_active = False
        try:
            if self._cdp is not None:
                await self._cdp.send("Page.stopScreencast")
        except Exception:
            pass
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()

    async def goto(self, url: str) -> None:
        assert self.page is not None
        # Clear cached screencast frame so the next observe() never sees a stale prior page!
        self._latest_jpeg = None
        self._latest_b64 = None
        self._latest_fp = None
        self._frame_event.clear()
        if self.page.url == url:
            await self.page.reload(wait_until="domcontentloaded", timeout=20000)
        else:
            await self.page.goto(url, wait_until="domcontentloaded", timeout=20000)
        # Wait briefly for a fresh compositor frame of the newly loaded page
        try:
            await asyncio.wait_for(self._frame_event.wait(), timeout=0.6)
        except asyncio.TimeoutError:
            pass

    async def _extract_dom(self) -> Dict[str, Any]:
        assert self.page is not None
        last_err: Optional[Exception] = None
        for _ in range(5):
            try:
                info = await self.page.evaluate(_DOM_EXTRACT_JS)
                self._ref_map = {r["ref"]: r for r in info.get("refs", [])}
                return info
            except Exception as e:
                last_err = e
                if "Execution context was destroyed" in str(e) or "Cannot find context" in str(e):
                    try:
                        await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                    await asyncio.sleep(0.08)
                    continue
                raise
        raise last_err if last_err else RuntimeError("DOM extraction failed")

    def _vp_to_coord(self, vx: float, vy: float) -> Tuple[int, int]:
        if self.coord_space == "norm1000":
            nx = max(0, min(1000, int(round(vx * 1000.0 / max(1, self.width)))))
            ny = max(0, min(1000, int(round(vy * 1000.0 / max(1, self.height)))))
            return nx, ny
        return int(round(vx)), int(round(vy))

    def _coord_to_vp(self, x: float, y: float) -> Tuple[int, int]:
        if self.coord_space == "norm1000":
            vx = max(0, min(self.width - 1, int(round(x * self.width / 1000.0))))
            vy = max(0, min(self.height - 1, int(round(y * self.height / 1000.0))))
            return vx, vy
        return (
            max(0, min(self.width - 1, int(round(x)))),
            max(0, min(self.height - 1, int(round(y)))),
        )

    def _format_dom_summary(
        self,
        info: Dict[str, Any],
        use_delta: bool = False,
        force_full: bool = False,
    ) -> Tuple[str, str]:
        """Format DOM summary; returns `(text, dom_mode)` where `dom_mode` is 'full' or 'delta'."""
        url = info.get("url", "")
        is_loading = bool(info.get("domLoading") or self._network_inflight > 0)
        has_modal = bool(info.get("hasModal", False))
        header = (
            f"Title: {info.get('title', '')} | Scroll: {info.get('scrollY', 0)}/{info.get('maxScroll', 0)}px"
            + (" | [LOADING]" if is_loading else "")
            + (" | [MODAL OPEN]" if has_modal else "")
        )
        if not self.include_dom:
            self._prev_obs_url = url
            self._prev_obs_loading = is_loading
            self._prev_obs_has_modal = has_modal
            self._prev_obs_refs = {}
            mode_note = (
                "[Mode: pixel-only, no DOM refs; output normalized [0..1000] coordinates]"
                if self.coord_space == "norm1000"
                else f"[Mode: pixel-only, no DOM refs; output {self.width}x{self.height} coordinates]"
            )
            return f"{header}\n{mode_note}", "pixel"

        cur_refs_list = info.get("refs", [])[:45]
        cur_map = {
            r["ref"]: (r["tag"], r["label"], *self._vp_to_coord(r["x"], r["y"]), bool(r.get("in_modal")))
            for r in cur_refs_list
        }

        state_flipped = (self._prev_obs_loading != is_loading) or (self._prev_obs_has_modal != has_modal)
        if use_delta and not force_full and not state_flipped and url == self._prev_obs_url and self._prev_obs_refs:
            added_or_changed: List[str] = []
            for r in cur_refs_list:
                ref = r["ref"]
                sig = cur_map[ref]
                if self._prev_obs_refs.get(ref) != sig:
                    m_flag = " *modal*" if r.get("in_modal") else ""
                    cx, cy = sig[2], sig[3]
                    added_or_changed.append(
                        f"+{ref} [{r['tag']}] \"{r['label']}\" ({cx},{cy}){m_flag}"
                    )
            removed = [ref for ref in self._prev_obs_refs if ref not in cur_map]
            # Use compact delta only when it is meaningfully smaller than full list
            if len(added_or_changed) + len(removed) < max(6, len(cur_refs_list) // 2):
                lines = [header]
                if not added_or_changed and not removed:
                    lines.append("(refs unchanged from previous full DOM; use exact refs e.g. CLICK e4)")
                else:
                    lines.extend(added_or_changed)
                    if removed:
                        lines.append(f"-removed: {','.join(removed)}")
                self._prev_obs_url = url
                self._prev_obs_loading = is_loading
                self._prev_obs_has_modal = has_modal
                self._prev_obs_refs = cur_map
                return "\n".join(lines), "delta"

        lines = [header]
        for r in cur_refs_list:
            m_flag = " *modal*" if r.get("in_modal") else ""
            cx, cy = self._vp_to_coord(r["x"], r["y"])
            lines.append(f"{r['ref']} [{r['tag']}] \"{r['label']}\" ({cx},{cy}){m_flag}")
        self._prev_obs_url = url
        self._prev_obs_loading = is_loading
        self._prev_obs_has_modal = has_modal
        self._prev_obs_refs = cur_map
        return "\n".join(lines), "full"

    async def inject_chaos_loading(self, duration_ms: int = 750, label: str = "Loading results...") -> None:
        """Chaos Injector: simulate a dynamic loading spinner overlay for WAIT -> ACT testing/data."""
        assert self.page is not None
        await self.page.evaluate(
            """([ms, label]) => {
              let el = document.getElementById('scua-chaos-spinner');
              if (el) el.remove();
              el = document.createElement('div');
              el.id = 'scua-chaos-spinner';
              el.className = 'scua-chaos-loading';
              el.setAttribute('aria-busy', 'true');
              el.setAttribute('data-loading', 'true');
              el.style.cssText = 'position:fixed;inset:0;background:rgba(255,255,255,0.82);backdrop-filter:blur(4px);display:flex;align-items:center;justify-content:center;z-index:2147483000;font-family:-apple-system,sans-serif;';
              el.innerHTML = `<div style="background:#0f172a;color:#fff;padding:14px 24px;border-radius:12px;font-size:15px;font-weight:600;box-shadow:0 12px 32px rgba(0,0,0,0.22);"></div>`;
              el.firstElementChild.textContent = label;
              document.documentElement.appendChild(el);
              setTimeout(() => { el.remove(); }, ms);
            }""",
            [duration_ms, label],
        )

    async def inject_chaos_modal(self, delay_ms: int = 120, title: str = "Flash Deal — Confirm?") -> None:
        """Chaos Injector: pop up an unexpected modal after delay_ms to test Freshness Guard & recovery."""
        assert self.page is not None
        await self.page.evaluate(
            """([ms, title]) => {
              setTimeout(() => {
                let el = document.getElementById('scua-chaos-modal');
                if (el) el.remove();
                el = document.createElement('div');
                el.id = 'scua-chaos-modal';
                el.setAttribute('role', 'dialog');
                el.setAttribute('aria-modal', 'true');
                el.style.cssText = 'position:fixed;inset:0;background:rgba(15,23,42,0.55);display:flex;align-items:center;justify-content:center;z-index:2147483100;font-family:-apple-system,sans-serif;';
                el.innerHTML = `<div style="background:#fff;color:#0f172a;padding:22px 26px;border-radius:14px;width:360px;box-shadow:0 18px 40px rgba(0,0,0,0.28);">
                  <h3 style="margin:0 0 8px 0;font-size:17px;"></h3>
                  <p style="margin:0 0 16px 0;font-size:13px;color:#475569;">Unexpected overlay injected mid-action. Dismiss to continue.</p>
                  <button id="scua-chaos-dismiss" onclick="document.getElementById('scua-chaos-modal').remove()" style="background:#2563eb;color:#fff;border:none;padding:8px 16px;border-radius:8px;cursor:pointer;font-weight:600;">Dismiss Popup</button>
                </div>`;
                el.querySelector("h3").textContent = title;
                document.documentElement.appendChild(el);
              }, ms);
            }""",
            [delay_ms, title],
        )

    async def observe(
        self,
        force_legacy_screenshot: bool = False,
        use_dom_delta: bool = False,
        force_full_dom: bool = False,
        fresh_after_ms: Optional[float] = None,
    ) -> FrameSnapshot:
        """Capture current observation.

        In streaming mode (`force_legacy_screenshot=False`), reads directly from the
        latest CDP screencast frame.
        When `fresh_after_ms` is provided (timestamp of last mutating action), verifies
        that the frame postdates that action; if Chrome screencast did not push a newer
        compositor frame, pulls a fast CDP frame so toggle actions never verify against
        a stale pre-action screenshot.
        """
        assert self.page is not None and self._cdp is not None
        t0 = time.perf_counter()

        source = "screencast"
        frame_fresh = True
        if force_legacy_screenshot:
            raw = await self.page.screenshot(type="jpeg", quality=self.jpeg_quality)
            b64 = base64.b64encode(raw).decode("ascii")
            fp = _frame_fingerprint(raw)
            source = "legacy_screenshot"
        else:
            now_ms = time.perf_counter() * 1000.0
            has_recent = self._latest_jpeg is not None and (now_ms - self._latest_ts_ms) < 2500.0
            postdates_action = self.postdates_action(self._latest_ts_ms, fresh_after_ms)
            if has_recent and postdates_action:
                raw = self._latest_jpeg
                b64 = self._latest_b64 or base64.b64encode(raw).decode("ascii")
                fp = self._latest_fp or _frame_fingerprint(raw)
            else:
                try:
                    res = await asyncio.wait_for(
                        self._cdp.send(
                            "Page.captureScreenshot",
                            {"format": "jpeg", "quality": self.jpeg_quality},
                        ),
                        timeout=0.6,
                    )
                    b64 = res["data"]
                    raw = base64.b64decode(b64)
                    fp = _frame_fingerprint(raw)
                    self._latest_jpeg = raw
                    self._latest_b64 = b64
                    self._latest_fp = fp
                    self._latest_ts_ms = time.perf_counter() * 1000.0
                    self._frame_seq += 1
                    source = "cdp_fresh_capture" if (fresh_after_ms is not None and has_recent) else "cdp_capture"
                    frame_fresh = True
                except Exception:
                    if self._latest_jpeg is not None:
                        raw = self._latest_jpeg
                        b64 = self._latest_b64 or base64.b64encode(raw).decode("ascii")
                        fp = self._latest_fp or _frame_fingerprint(raw)
                        source = "screencast_stale"
                        frame_fresh = False
                    else:
                        raise

        dom_info = await self._extract_dom()
        vis_diff = _frame_diff_ratio(self._prev_obs_fp, fp) if self._prev_obs_fp is not None else 1.0
        self._prev_obs_fp = fp
        dom_summary, dom_mode = self._format_dom_summary(
            dom_info,
            use_delta=use_dom_delta,
            force_full=force_full_dom,
        )
        is_loading = bool(dom_info.get("domLoading", False) or self._network_inflight > 0)
        capture_ms = (time.perf_counter() - t0) * 1000.0

        return FrameSnapshot(
            jpeg_bytes=raw,
            b64=b64,
            fingerprint=fp,
            timestamp_ms=time.perf_counter() * 1000.0,
            frame_seq=self._frame_seq,
            url=dom_info.get("url", self.page.url),
            dom_refs=dom_info.get("refs", []),
            dom_summary=dom_summary,
            dom_mode=dom_mode,
            has_modal=bool(dom_info.get("hasModal", False)),
            loading=is_loading,
            network_inflight=self._network_inflight,
            visual_diff=vis_diff,
            capture_ms=capture_ms,
            source=source,
            frame_fresh=frame_fresh,
        )

    async def check_freshness(
        self,
        turn_start_url: str,
        turn_start_had_modal: bool,
        prev_action_fp: Optional[bytes],
        mutation_threshold: float = 0.14,
    ) -> Tuple[bool, str]:
        """Skydive-style `client_action_freshness` check before executing next chunk line.

        Returns `(is_fresh, stale_reason)`.
        Aborts stale remaining actions if:
        1. Page URL navigated unexpectedly mid-chunk;
        2. A new modal/dialog popped up mid-chunk;
        3. Visual frame mutated by >= `mutation_threshold` (major layout change).
        """
        assert self.page is not None
        if self.page.url != turn_start_url:
            return False, f"url_changed ({turn_start_url} -> {self.page.url})"

        dom_info = await self._extract_dom()
        if dom_info.get("hasModal", False) and not turn_start_had_modal:
            return False, f"unexpected_modal ({dom_info.get('modalIds', ['dialog'])})"

        if prev_action_fp is not None and self._latest_fp is not None:
            diff = _frame_diff_ratio(prev_action_fp, self._latest_fp)
            if diff >= mutation_threshold:
                return False, f"major_visual_mutation (diff={diff:.3f})"

        return True, ""

    def _resolve_target(self, d: Directive) -> Optional[Tuple[int, int]]:
        if d.coords is not None:
            return self._coord_to_vp(d.coords[0], d.coords[1])
        if d.ref is not None and d.ref in self._ref_map:
            r = self._ref_map[d.ref]
            return int(r["x"]), int(r["y"])
        return None

    async def update_hud(self, status: str, detail: str = "", badge: str = "STREAM-CUA") -> None:
        """Render a lightweight click-through Skydive-style floating HUD pill in the page."""
        if not self.enable_hud or self.page is None:
            return
        try:
            await self.page.evaluate(
                """([badge, status, detail]) => {
                  let root = document.getElementById('scua-hud-root');
                  if (!root) {
                    root = document.createElement('div');
                    root.id = 'scua-hud-root';
                    root.style.cssText = 'position:fixed;top:14px;right:18px;z-index:2147483647;pointer-events:none;font-family:-apple-system,BlinkMacSystemFont,sans-serif;';
                    document.documentElement.appendChild(root);
                  }
                  const escape = (value) => {
                    const node = document.createElement('span');
                    node.textContent = value;
                    return node.innerHTML;
                  };
                  badge = escape(badge);
                  status = escape(status);
                  detail = escape(detail);
                  root.innerHTML = `
                    <div style="background:rgba(15,23,42,0.88);backdrop-filter:blur(10px);color:#f8fafc;
                      padding:10px 16px;border-radius:14px;border:1px solid rgba(96,165,250,0.45);
                      box-shadow:0 10px 28px rgba(15,23,42,0.28);max-width:390px;">
                      <div style="display:flex;align-items:center;gap:8px;font-size:11px;font-weight:700;letter-spacing:0.06em;color:#60a5fa;">
                        <span style="width:8px;height:8px;border-radius:50%;background:#34d399;display:inline-block;"></span>
                        <span>${badge}</span>
                      </div>
                      <div style="font-size:13px;font-weight:700;margin-top:4px;color:#ffffff;">${status}</div>
                      ${detail ? `<div style="font-size:11.5px;color:#cbd5e1;margin-top:3px;font-family:ui-monospace,Menlo,monospace;">${detail}</div>` : ''}
                    </div>`;
                }""",
                [badge, status, detail],
            )
        except Exception:
            pass

    async def show_click_ripple(self, x: int, y: int, label: str = "") -> None:
        """Render a brief click-through target ring on the live page for visual demos."""
        if not self.enable_hud or self.page is None:
            return
        try:
            await self.page.evaluate(
                """([x, y, label]) => {
                  const dot = document.createElement('div');
                  dot.style.cssText = `position:fixed;left:${x-16}px;top:${y-16}px;width:32px;height:32px;
                    border-radius:50%;border:3px solid #2563eb;background:rgba(59,130,246,0.22);
                    z-index:2147483646;pointer-events:none;transition:all 0.45s ease-out;`;
                  if (label) {
                    const tag = document.createElement('span');
                    tag.textContent = label;
                    tag.style.cssText = 'position:absolute;left:36px;top:4px;background:#1e3a8a;color:#fff;font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;white-space:nowrap;font-family:ui-monospace,monospace;';
                    dot.appendChild(tag);
                  }
                  document.documentElement.appendChild(dot);
                  requestAnimationFrame(() => { dot.style.transform = 'scale(1.35)'; dot.style.opacity = '0.85'; });
                  setTimeout(() => { dot.style.opacity = '0'; setTimeout(() => dot.remove(), 350); }, 550);
                }""",
                [x, y, label],
            )
        except Exception:
            pass

    async def execute_directive(self, d: Directive) -> ActionExecResult:
        """Execute a single parsed Directive immediately on the live page."""
        assert self.page is not None
        t0 = time.perf_counter()
        try:
            if self.coord_space == "norm1000":
                for coords in (d.coords, d.coords2):
                    if coords and not all(0 <= a <= 1000 for a in coords):
                        raise ValueError("Coordinates outside normalized range")
            if not self.include_dom and (d.ref is not None or d.kind == "SELECT"):
                raise ValueError("DOM references are disabled")
            if d.kind == "CLICK":
                xy = self._resolve_target(d)
                if xy is None:
                    return ActionExecResult(
                        ok=False,
                        directive=d,
                        message=f"unknown target {d.ref}",
                        dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                await self.show_click_ripple(xy[0], xy[1], f"CLICK {d.ref or xy}")
                await self.page.mouse.click(xy[0], xy[1])
                disp_xy = self._vp_to_coord(xy[0], xy[1])
                msg = f"clicked {d.ref or disp_xy} at {disp_xy}"

            elif d.kind == "DBLCLICK":
                xy = self._resolve_target(d)
                if xy is None:
                    return ActionExecResult(
                        ok=False,
                        directive=d,
                        message=f"unknown target {d.ref}",
                        dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                await self.show_click_ripple(xy[0], xy[1], f"DBLCLICK {d.ref or xy}")
                await self.page.mouse.dblclick(xy[0], xy[1])
                disp_xy = self._vp_to_coord(xy[0], xy[1])
                msg = f"dblclicked {d.ref or disp_xy} at {disp_xy}"

            elif d.kind == "DRAG":
                if d.coords is None or d.coords2 is None:
                    return ActionExecResult(
                        ok=False,
                        directive=d,
                        message="DRAG requires x1 y1 x2 y2",
                        dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                p1 = self._coord_to_vp(d.coords[0], d.coords[1])
                p2 = self._coord_to_vp(d.coords2[0], d.coords2[1])
                await self.page.mouse.move(p1[0], p1[1])
                await self.page.mouse.down()
                await self.page.mouse.move(p2[0], p2[1], steps=12)
                await self.page.mouse.up()
                msg = f"dragged {d.coords} -> {d.coords2}"

            elif d.kind == "TYPE":
                if d.ref is not None:
                    xy = self._resolve_target(d)
                    if xy is None:
                        return ActionExecResult(
                            ok=False,
                            directive=d,
                            message=f"unknown input ref {d.ref}",
                            dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    await self.show_click_ripple(xy[0], xy[1], f"TYPE {d.ref}")
                    await self.page.mouse.click(xy[0], xy[1])
                    select_all = "Meta+a" if platform.system() == "Darwin" else "Control+a"
                    await self.page.keyboard.press(select_all)
                    await self.page.keyboard.press("Backspace")
                await self.page.keyboard.type(d.text or "", delay=8)
                msg = f"typed '{d.text}'"

            elif d.kind == "SELECT":
                if d.ref is not None:
                    loc = self.page.locator(f'[data-scua-ref="{d.ref}"]').first
                    try:
                        await loc.select_option(label=d.text or "", timeout=2000)
                    except Exception:
                        await loc.select_option(value=d.text or "", timeout=2000)
                    msg = f"selected '{d.text}' on {d.ref}"
                else:
                    return ActionExecResult(
                        ok=False,
                        directive=d,
                        message="SELECT requires ref",
                        dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                    )

            elif d.kind == "BACK":
                await self.page.go_back(wait_until="domcontentloaded", timeout=10000)
                msg = "went back"

            elif d.kind == "KEY":
                raw_key = d.text or "Enter"
                norm_key = normalize_shortcut(raw_key)
                if is_closing_shortcut(norm_key):
                    return ActionExecResult(
                        ok=False,
                        directive=d,
                        message=f"blocked tab/browser-closing hotkey {norm_key}",
                        dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                await self.page.keyboard.press(norm_key)
                msg = f"pressed {norm_key}"

            elif d.kind == "SCROLL":
                amt = d.amount or 500
                dx, dy = 0, 0
                if d.direction == "down":
                    dy = amt
                elif d.direction == "up":
                    dy = -amt
                elif d.direction == "right":
                    dx = amt
                elif d.direction == "left":
                    dx = -amt
                await self.page.mouse.wheel(dx, dy)
                msg = f"scrolled {d.direction} {amt}px"

            elif d.kind == "GOTO":
                from urllib.parse import urlsplit
                target = urlsplit(d.text or "")
                if target.scheme not in ("http", "https") or not target.hostname:
                    raise ValueError("GOTO expects an HTTP(S) URL")
                await self.goto(d.text or "")
                msg = f"navigated to {d.text}"

            elif d.kind == "WAIT":
                ms = d.amount or 300
                await asyncio.sleep(ms / 1000.0)
                msg = f"waited {ms}ms"

            elif d.kind == "DONE":
                msg = f"done: {d.text}"

            else:
                return ActionExecResult(
                    ok=False,
                    directive=d,
                    message=f"unsupported directive {d.kind}",
                    dispatch_ms=(time.perf_counter() - t0) * 1000.0,
                )

            return ActionExecResult(
                ok=True,
                directive=d,
                message=msg,
                dispatch_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            return ActionExecResult(
                ok=False,
                directive=d,
                message=f"error: {e}",
                dispatch_ms=(time.perf_counter() - t0) * 1000.0,
            )
