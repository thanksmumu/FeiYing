"""Compact line protocol. Each complete line carries one directive.
Coordinates are normalized to 0..1000. See SYSTEM_PROMPT_COMPACT for examples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


ACTION_VERBS = {
    "CLICK",
    "DBLCLICK",
    "DRAG",
    "TYPE",
    "SELECT",
    "KEY",
    "SCROLL",
    "GOTO",
    "BACK",
    "WAIT",
    "DONE",
}

META_VERBS = {"THINK", "NOTE"}


@dataclass
class Directive:
    """Single parsed line from the streaming model output."""

    kind: str  # "THINK", "NOTE", or one of ACTION_VERBS
    raw: str
    ref: Optional[str] = None
    coords: Optional[Tuple[int, int]] = None
    coords2: Optional[Tuple[int, int]] = None
    text: Optional[str] = None
    direction: Optional[str] = None
    amount: Optional[int] = None
    seq_index: int = 0

    @property
    def is_action(self) -> bool:
        return self.kind in ACTION_VERBS

    @property
    def is_terminal(self) -> bool:
        return self.kind == "DONE"

    def compact_str(self) -> str:
        """Canonical compact form for history / SASH logging."""
        if self.kind in META_VERBS:
            return f"{self.kind}: {self.text or ''}".strip()
        return self.raw.strip()


_REF_RE = re.compile(r"^e\d+$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```")


def _parse_ref(tok: str) -> Optional[str]:
    cleaned = tok.strip().strip("[](),")
    if _REF_RE.match(cleaned):
        return cleaned.lower()
    return None


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def parse_line(line: str, seq_index: int = 0) -> Optional[Directive]:
    """Parse a single completed output line into a Directive (or None if blank/ignored)."""
    s = line.strip()
    if not s or _FENCE_RE.match(s):
        return None

    # Handle THINK: / NOTE: prefixes (case-insensitive)
    m_meta = re.match(r"^(THINK|NOTE)\s*[:：]\s*(.*)$", s, re.IGNORECASE)
    if m_meta:
        kind = m_meta.group(1).upper()
        body = m_meta.group(2).strip()
        return Directive(kind=kind, raw=s, text=body, seq_index=seq_index)

    # Action verbs
    parts = s.split(None, 1)
    verb = parts[0].upper().rstrip(":")
    rest = parts[1].strip() if len(parts) > 1 else ""

    if verb not in ACTION_VERBS:
        return None

    if verb in ("CLICK", "DBLCLICK"):
        toks = rest.split()
        if len(toks) == 1:
            ref = _parse_ref(toks[0])
            if ref is not None:
                return Directive(kind=verb, raw=s, ref=ref, seq_index=seq_index)
        if len(toks) == 2:
            try:
                x = int(float(toks[0].strip("()[],")))
                y = int(float(toks[1].strip("()[],")))
                if x >= 0 and y >= 0:
                    return Directive(kind=verb, raw=s, coords=(x, y), seq_index=seq_index)
            except (ValueError, OverflowError):
                pass
        return None

    if verb == "DRAG":
        nums = re.findall(r"-?\d+(?:\.\d+)?", rest)
        if len(nums) >= 4:
            return Directive(
                kind="DRAG",
                raw=s,
                coords=(int(float(nums[0])), int(float(nums[1]))),
                coords2=(int(float(nums[2])), int(float(nums[3]))),
                seq_index=seq_index,
            )
        return None

    if verb == "TYPE":
        if not rest:
            return None
        # Check if first token is a ref: TYPE e5 "hello" (also tolerates accidental TYPE [e5] "hello")
        sub = rest.split(None, 1)
        if len(sub) == 2:
            ref = _parse_ref(sub[0])
            if ref is not None:
                return Directive(
                    kind="TYPE",
                    raw=s,
                    ref=ref,
                    text=_strip_quotes(sub[1]),
                    seq_index=seq_index,
                )
        return Directive(kind="TYPE", raw=s, text=_strip_quotes(rest), seq_index=seq_index)

    if verb == "SELECT":
        if not rest:
            return None
        sub = rest.split(None, 1)
        if len(sub) == 2:
            ref = _parse_ref(sub[0])
            if ref is not None:
                return Directive(
                    kind="SELECT",
                    raw=s,
                    ref=ref,
                    text=_strip_quotes(sub[1]),
                    seq_index=seq_index,
                )
        return Directive(kind="SELECT", raw=s, text=_strip_quotes(rest), seq_index=seq_index)

    if verb == "BACK":
        return Directive(kind="BACK", raw=s, seq_index=seq_index)

    if verb == "KEY":
        key = _strip_quotes(rest)
        if not key:
            return None
        return Directive(kind="KEY", raw=s, text=key, seq_index=seq_index)

    if verb == "SCROLL":
        toks = rest.split()
        direction = toks[0].lower() if toks else "down"
        if direction not in ("up", "down", "left", "right"):
            direction = "down"
        amount = 500
        if len(toks) >= 2:
            try:
                val = float(toks[1])
                amount = max(50, min(5000, int(val))) if val < 1e9 else 500
            except (ValueError, OverflowError):
                amount = 500
        return Directive(
            kind="SCROLL",
            raw=s,
            direction=direction,
            amount=amount,
            seq_index=seq_index,
        )

    if verb == "GOTO":
        url = _strip_quotes(rest)
        if not url:
            return None
        return Directive(kind="GOTO", raw=s, text=url, seq_index=seq_index)

    if verb == "WAIT":
        ms = 300
        if rest:
            try:
                ms = max(50, min(5000, int(float(rest.split()[0]))))
            except (ValueError, OverflowError):
                ms = 300
        return Directive(kind="WAIT", raw=s, amount=ms, seq_index=seq_index)

    if verb == "DONE":
        return Directive(kind="DONE", raw=s, text=_strip_quotes(rest), seq_index=seq_index)

    return None


@dataclass
class IncrementalLineParser:
    """Feeds raw token chunks and yields complete Directives the instant '\n' arrives."""

    buffer: str = ""
    emitted_count: int = 0
    history: List[Directive] = field(default_factory=list)

    def _parse(self, line: str) -> Optional[Directive]:
        directive = parse_line(line, seq_index=self.emitted_count)
        first = line.strip().split(None, 1)
        if directive is None and first and first[0].upper().rstrip(":") in ACTION_VERBS:
            return Directive(kind="INVALID", raw=line, seq_index=self.emitted_count)
        return directive

    def feed(self, chunk: str) -> List[Directive]:
        self.buffer += chunk
        out: List[Directive] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            d = self._parse(line)
            if d is not None:
                self.emitted_count += 1
                self.history.append(d)
                out.append(d)
        return out

    def flush(self) -> List[Directive]:
        """Parse any trailing line after EOS."""
        out: List[Directive] = []
        if self.buffer.strip():
            d = self._parse(self.buffer)
            if d is not None:
                self.emitted_count += 1
                self.history.append(d)
                out.append(d)
        self.buffer = ""
        return out


def format_obs_header(
    step: int,
    url: str,
    *,
    t_rel_s: Optional[float] = None,
    loading: bool = False,
    visual_diff: Optional[float] = None,
    has_modal: bool = False,
    dom_mode: str = "full",
) -> str:
    """Format the observation header for a browser turn."""
    parts = [f"Step {step}"]
    if t_rel_s is not None:
        parts.append(f"t={t_rel_s:.2f}s")
    parts.append(url)
    if loading:
        parts.append("loading=true")
    if visual_diff is not None:
        parts.append(f"diff={visual_diff:.2f}")
    if has_modal:
        parts.append("modal=true")
    if dom_mode != "full":
        parts.append(f"dom={dom_mode}")
    return "[" + " | ".join(parts) + "]"


SYSTEM_PROMPT_COMPACT = """You are a fast, accurate real-time Web Agent.
Output ONLY compact line directives (no markdown fences, no JSON, no prose outside directives).

Available directives (one per line):
- THINK: <brief reasoning ONLY when a decision is genuinely complex, ambiguous, or finalizing>
- NOTE: <1-sentence factual working memory (<=20 words) whenever reading/scrolling info needed later>
- CLICK <ref|x y>          e.g. CLICK e4   or   CLICK 500 450 (normalized [0..1000] x [0..1000])
- DBLCLICK <ref|x y>
- DRAG <x1> <y1> <x2> <y2> drag smoothly in normalized [0..1000] coordinates
- TYPE <ref> "<text>"      e.g. TYPE e3 "wireless mouse"   or   TYPE "wireless mouse"
- SELECT <ref> "<option>"  e.g. SELECT e7 "Price: Low to High"
- KEY <key>                e.g. KEY Enter
- SCROLL <up|down> <px>    e.g. SCROLL down 520
- GOTO <url>
- BACK
- WAIT <ms>                e.g. WAIT 250 (use when loading=true or spinner is visible)
- DONE "<final answer>"

Coordinate convention:
- All (x, y) coordinates (both in DOM hints and in CLICK/DBLCLICK/DRAG) are normalized integers in [0, 1000] relative to the screenshot (0 0 = top-left, 1000 1000 = bottom-right).
- When DOM refs (e1, e2, ...) are provided, prefer exact refs; when operating on pure pixels without DOM refs, output normalized [0, 1000] coordinates directly.

Efficiency & real-time rules:
1. Simple clicks/navigation: skip THINK and emit the action directly.
2. Reading/scrolling content you will need later: emit one ultra-short NOTE: line before acting so facts survive visual history resets.
3. Action chunking: for deterministic consecutive steps on the SAME screen (e.g. CLICK input + TYPE text + KEY Enter), emit at most 2-3 lines together so the harness executes them immediately as they stream. NEVER emit DONE in the same turn as CLICK/TYPE/SCROLL — always observe the updated screen first.
4. Loading/dynamic pages: if loading=true or a spinner is blocking the target, emit WAIT 250 instead of blind-clicking.
5. Mid-task user updates: if a [USER_INTERRUPT] message arrives, adapt immediately to the updated requirement.
6. Complex decisions or final answers: emit a concise THINK: line before acting or calling DONE.
"""
