"""Inspect repeated Web action batches against a fresh post-action observation."""

from __future__ import annotations

from collections import deque

from .cdp_browser import _frame_diff_ratio


def _batch(directives):
    # Preserve text payloads verbatim. "A" and "a" may be different corrections.
    return tuple(
        (d.kind, d.ref, d.coords, d.coords2, d.text, d.direction, d.amount)
        for d in directives if d.kind not in ("WAIT", "DONE")
    )


def _view(obs):
    # DOM delta serialization changes from one frame to another. Compare the
    # actual exposed refs and title/scroll header; never use hidden pixel-mode refs.
    refs = () if obs.dom_mode == "pixel" else tuple(
        (r.get("ref"), r.get("tag"), r.get("label"), r.get("x"), r.get("y"), r.get("in_modal"))
        for r in obs.dom_refs[:45]
    )
    return obs.url, obs.has_modal, obs.dom_summary.partition("\n")[0], refs


def _describe(batch):
    # Quote no input payloads or URLs in notices.
    return " + ".join(
        kind + (" " + ref if ref else f" {xy}" if xy else "")
        for kind, ref, xy, *_ in batch
    )[:150]


class WebRecovery:
    """Episode-local monitor. Only buffer model output during a confirmed cycle."""

    def __init__(self):
        self.history = deque(maxlen=6)
        self.reset()

    def reset(self):
        self.history.clear()
        self.period = 0
        self.rejections = 0

    def observe(self, obs, updated):
        """Compare the new capture with the screen before the last cycle."""
        if updated or obs.loading or not obs.frame_fresh:
            self.reset()
        if not self.period:
            return ""
        target, view, fp = self.history[-self.period]
        if _view(obs) != view or _frame_diff_ratio(fp, obs.fingerprint) >= 0.015:
            self.reset()
            return ""
        attempts = f" {self.rejections} replay(s) already withheld." if self.rejections else ""
        return (
            f"[RECOVERY] After two {self.period}-step cycles the visible state still matches "
            f"the start of the cycle. The next repeated batch would be {_describe(target)}."
            f"{attempts} Verify the actual outcome on the latest screen and check focus, "
            "target and remaining requirements. An identical batch will be withheld. "
            "If unfinished, choose a different approach. Do not claim success without evidence."
        )

    def reject(self, proposed):
        """Check an entire executable batch, not its first click."""
        if self.period and _batch(proposed) == self.history[-self.period][0]:
            self.rejections += 1
            return True
        return False

    def record(self, obs, results):
        # Failed dispatches also provide evidence. A guard-cancelled stale action
        # never reached the page and must not appear in the comparison.
        sig = _batch(r.directive for r in results if not r.stale_aborted)
        if not sig:
            return
        if self.period:
            self.reset()  # a different proposal reached the browser
        if obs.loading or not obs.frame_fresh:
            return
        self.history.append((sig, _view(obs), obs.fingerprint))
        signatures = [s for s, _, _ in self.history]
        for k in (1, 2, 3):
            if len(signatures) >= 2*k and signatures[-k:] == signatures[-2*k:-k]:
                self.period = k
                return
