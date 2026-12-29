"""Web SASH V3 memory. Keep the prompt prefix immutable until rollover."""
from __future__ import annotations

import re
from collections import OrderedDict, deque
from typing import Optional

from .sash_memory import SashMemoryManager

_RULES = """
Memory:
* User updates override conflicting instructions only. [SET key] replaces a field, [DROP key] cancels it, [RESET] replaces the task. [DRAFT key] is interim speech: wait for confirmation before committing changes.
* Optional NOTE: TODO key=text, NOTE: DONE key=text, NOTE: BLOCKED key=text or NOTE: FACT key=text. Use a stable key per item. Verify completion on screen.
* To inspect a listed past screen, reply only NOTE: RECALL step_number (one integer). Historical controls and coordinates may be stale.
"""
_KEY = r"[\w.-]{1,40}"
_EDIT = re.compile(rf"\[(SET|DROP|DRAFT) ({_KEY})\]\s*(.*)", re.S)
_NOTE = re.compile(rf"(TODO|DONE|BLOCKED|FACT)\s+({_KEY})\s*=\s*(.+)", re.S)


def _clip(text, size):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size - 1] + "…"


def _put(book, key, value, limit):
    book[key] = value
    book.move_to_end(key)
    while len(book) > limit:
        book.popitem(last=False)


class WebSashV3(SashMemoryManager):
    """Track observations separately from confirmed user edits and dispatch results."""

    def __init__(self, system_prompt, task_goal, max_lower_turns=6, **kwargs):
        if max_lower_turns < 2:
            raise ValueError("Web SASH V3 needs at least two image slots")
        super().__init__(system_prompt + _RULES, task_goal, max_lower_turns, **kwargs)
        self._slots = max_lower_turns
        self._goals = OrderedDict()
        self._drafts = OrderedDict()
        self._notes = OrderedDict()
        self._trace = deque(maxlen=12)
        self._frames = OrderedDict()
        self._request: Optional[int] = None
        self._screen = None
        self._block = ""
        self._task = task_goal
        self._seq = 0

    def _edit(self, text):
        """Only explicit, user-side tags can replace, shorten or cancel goals."""
        text = text.strip()
        if not text:
            return
        if text.startswith("[RESET]") and text[7:].strip():
            self._task = text[7:].strip()
            for book in (self._goals, self._drafts, self._notes, self._trace, self._frames):
                book.clear()
            return True
        match = _EDIT.fullmatch(text)
        if match:
            kind, key, value = match.groups()
            if kind == "DRAFT":
                _put(self._drafts, key, text, 4)
                return
            if kind == "SET" and not value.strip():
                return
            self._drafts.pop(key, None)
            self._notes.pop(key, None)
        else:
            self._seq += 1
            key = self._seq
        _put(self._goals, key, text, 12)
        return bool(match)

    @staticmethod
    def recall_step(raw):
        match = re.fullmatch(r"NOTE\s*[:：]\s*RECALL\s+(\d{1,8})", raw.strip(), re.I)
        return int(match[1]) if match else None

    def record_turn(self, *, results=(), interrupted=False, abort="", recall=None, **turn):
        """Add browser receipts and user revisions, then freeze them on rollover."""
        update = turn.get("user_interrupt")
        revised = False
        if update:
            for part in re.split(r"\n\[USER_INTERRUPT t=[\d.]+s\] ", update):
                if self._edit(part):
                    revised = True
        step = self.total_steps + 1
        for r in results:
            if r.directive.kind in ("WAIT", "DONE"):
                continue
            status = "SKIPPED" if r.stale_aborted else ("SENT" if r.ok else "FAILED")
            self._trace.append(f"s{step} {status} {_clip(r.directive.raw, 100)} / {_clip(r.message, 68)}")
        if interrupted or abort:
            reason = "new user input" if interrupted else abort
            self._trace.append(f"s{step} STOPPED {_clip(reason, 80)}")
        self._request = recall
        if recall is not None or revised:
            self.max_lower_turns = 1  # establish the new prefix before the next observation

        notes = turn["notes"]
        durable = not (interrupted or abort or self.has_drafts)
        if not (interrupted or self.has_drafts) and self._request is None:
            for note in notes:
                m = _NOTE.fullmatch(note)
                # Preserve explicit reports of a failed attempt, never a claim of completion.
                if abort and not (abort == "execution_failed" and m and m.group(1) == "BLOCKED"):
                    continue
                key = m.group(2) if m else ("free", note)
                _put(self._notes, key, f"s{step} {_clip(note, 140)}", 12)
        # Store pre-action frames, never the result of the action on this turn.
        if self._request is None and turn["image_b64"] and (
            (notes and durable) or len(self.lower) + 1 >= self.max_lower_turns
        ):
            _put(self._frames, step, turn["image_b64"], 8)
        return super().record_turn(**turn)

    def flush_sawtooth(self):
        if not self.lower:
            return
        self.lower.clear()
        self.metrics.sawtooth_flushes += 1
        self._pending_goal_override = None
        # Freeze the snapshot: staging a new event must not mutate the existing prefix.
        self.task_goal = self._task
        sections = []
        for heading, rows in [
            ("User updates, oldest first. Latest change wins on conflict", self._goals.values()),
            ("Unconfirmed speech", self._drafts.values()),
            ("Model notes and reported progress. Check against user updates and screen", self._notes.values()),
            ("Action history. SENT means dispatched, verify the effect", self._trace),
        ]:
            if rows:
                sections.append(f"[{heading}]\n" + "\n".join(rows))
        if self._frames:
            sections.append("[Available past screen steps] " + ", ".join(map(str, self._frames)))
        self._screen = None
        if self._request is not None:
            if self._request in self._frames:
                self._screen = (self._request, self._frames[self._request])
            else:
                sections.append(f"[Screen s{self._request} unavailable. Use the current screen.]")
        self._request = None
        self.max_lower_turns = self._slots - int(self._screen is not None)
        self._block = "\n".join(sections)

    @property
    def has_drafts(self) -> bool:
        return bool(self._drafts)

    @property
    def recalled_step(self):
        return self._screen[0] if self._screen is not None else None

    def _upper_memory_block(self):
        return self._block

    def build_prefix_messages(self):
        messages = super().build_prefix_messages()
        if self._screen is not None:
            step, image = self._screen
            messages.extend([
                {"role": "user", "content": [
                    {"type": "text", "text": f"[Historical pre-action screen s{step}, for reference only]"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                ]},
                {"role": "assistant", "content": "Historical screen noted."},
            ])
        return messages
