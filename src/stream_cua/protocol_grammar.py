"""Optional XGrammar syntax constraint for compact actions.
It cannot check whether a target exists or its coordinates are in range.
"""

from __future__ import annotations

STREAM_CUA_EBNF = r'''
root ::= meta-prefix? body

meta-prefix ::= (think-line "\n" (note-line "\n")?) | (note-line "\n" (think-line "\n")?)
think-line ::= "THINK: " line-text
note-line ::= "NOTE: " line-text

body ::= done-line | wait-line | action-chunk
action-chunk ::= action-line ("\n" action-line)? ("\n" action-line)?

action-line ::= click-line | dblclick-line | drag-line | type-line | select-line | key-line | scroll-line | goto-line | back-line

click-line ::= "CLICK " target
dblclick-line ::= "DBLCLICK " target
drag-line ::= "DRAG " coord " " coord
target ::= ref | coord
ref ::= "e" digits
coord ::= digits " " digits

type-line ::= "TYPE " (ref " ")? quoted-str
select-line ::= "SELECT " ref " " quoted-str
key-line ::= "KEY " key-token
scroll-line ::= "SCROLL " ("up" | "down" | "left" | "right") " " digits
goto-line ::= "GOTO " url-token
back-line ::= "BACK"
wait-line ::= "WAIT " digits
done-line ::= "DONE " quoted-str

digits ::= [0-9]{1,5}
key-token ::= [A-Za-z0-9_+\-]+
url-token ::= [^\n\r\t ]+
line-text ::= [^\n\r]+
quoted-str ::= "\"" quoted-char* "\""
quoted-char ::= [^"\\\n\r] | "\\" [^\n\r]
'''.strip()

# V3 can request a historical screenshot without sending a browser command.
WEB_V3_EBNF = STREAM_CUA_EBNF.replace(
    "root ::= meta-prefix? body",
    'root ::= (meta-prefix? body) | ("NOTE: RECALL " [0-9]{1,8})',
    1,
)
