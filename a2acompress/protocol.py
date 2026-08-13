"""The compact A2A wire format.

One session (one task trajectory) encodes to one text payload:

    #<task>|<agent names, comma separated>
    <record line>
    <record line>
    ...

A record line is

    <kind>|<from>|<to>|<ids>|<refs>|<body>

with `|`-separated fields, trailing empty fields dropped, and

* `kind`   one character (see canonical.KIND_CODES)
* `from`/`to`  base36 index into the session's agent table
* `ids`    empty when the identifier is the positional default `m<seq>` and the
           parent is the previous record; otherwise `id`, `^parent`, or
           `id^parent`
* `refs`   comma-separated identifiers, omitted when empty
* `body`   `;`-separated fields, either positional or `key=value`, with schema
           defaults omitted and short keys

Two content-level transforms run on top of that:

* **value references** — a body string value that already appeared verbatim
  earlier in the session is replaced by `$<base36>`.  Nothing has to be shipped
  for this: the first literal occurrence is the definition, and the decoder
  rebuilds the same table by replaying the session.
* **sequence dictionary** — optional, learned on the training split, applied
  line by line to the finished payload (see `dictionary.py`).

Everything in here is reversible.  `decode_session(encode_session(x)) == x` is
checked by `verify.py` for every configuration the optimizer considers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from .canonical import (
    BODY_SCHEMA,
    CODE_KINDS,
    KIND_CODES,
    KINDS,
    canonicalize,
    default_body,
)
from .dictionary import ALPHABET, Dictionary

PROTOCOL_VERSION = "a2c/1"

FIELD_SEPARATOR = "|"
BODY_SEPARATOR = ";"
REF_PREFIX = "$"
JSON_MARKER = "!"
EXTRA_MARKER = "."
KEYED_ITEM = re.compile(r"^!?\.?[A-Za-z_][A-Za-z0-9_]*=")
REF_TOKEN = re.compile(r"^\$[0-9a-z]+$")


@dataclass(frozen=True)
class ProtocolOptions:
    """Feature flags for one protocol variant.

    v1 ships with the baseline features on.  The remaining flags are the
    focused improvements the optimizer is allowed to switch on, one per cycle.
    """

    # --- v1 baseline -----------------------------------------------------
    short_keys: bool = True
    omit_defaults: bool = True
    implicit_ids: bool = True
    value_refs: bool = True
    min_ref_chars: int = 24
    # --- improvement flags ----------------------------------------------
    lazy_bootstrap: bool = False
    positional_body: bool = False
    packed_header: bool = False
    prune_unprofitable: bool = False
    compact_bootstrap: bool = False
    aggressive_refs: bool = False
    minimal_instructions: bool = False
    inline_backrefs: bool = False
    #: Minimum matched span, in characters, for one inline backreference.
    #: 12 won the training-set probe sweep once refs got the two-field short
    #: form and the measured ref-vs-literal drop guard; net-negative refs are
    #: filtered by cost, so a low floor is safe.
    backref_min_span: int = 12
    #: Shrink ref spans by a few chars when the measured token cost of the
    #: surrounding literals improves (splices that cut words waste tokens).
    token_aligned_refs: bool = False
    #: Join record fields with tabs instead of pipes; a tab merges with the
    #: following token in cl100k_base far more often than `|` does.
    tab_separators: bool = False

    @property
    def field_separator(self) -> str:
        return "\t" if self.tab_separators else FIELD_SEPARATOR

    @property
    def ref_threshold(self) -> int:
        """Minimum value length that earns a session-scoped reference."""
        return 8 if self.aggressive_refs else self.min_ref_chars

    def to_json(self) -> dict[str, Any]:
        payload = {name: getattr(self, name) for name in self.__dataclass_fields__}
        payload["version"] = PROTOCOL_VERSION
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "ProtocolOptions":
        known = {name: payload[name] for name in cls.__dataclass_fields__ if name in payload}
        return cls(**known)

    def with_flag(self, name: str, value: bool = True) -> "ProtocolOptions":
        return replace(self, **{name: value})


#: Improvement flags in the order the optimizer prefers them when several
#: diagnostics fire at once.
IMPROVEMENT_FLAGS: tuple[str, ...] = (
    "lazy_bootstrap",
    "positional_body",
    "packed_header",
    "prune_unprofitable",
    "compact_bootstrap",
    "aggressive_refs",
    "minimal_instructions",
    "inline_backrefs",
    "token_aligned_refs",
    "tab_separators",
)

#: Which family of the brief's allowed improvements each flag belongs to.
IMPROVEMENT_FAMILY: dict[str, str] = {
    "lazy_bootstrap": "dictionary-bootstrap strategy",
    "compact_bootstrap": "dictionary-bootstrap strategy",
    "positional_body": "schema shortening",
    "packed_header": "schema shortening",
    "prune_unprofitable": "vocabulary pruning",
    "aggressive_refs": "reference reuse",
    "minimal_instructions": "instruction shortening",
    "inline_backrefs": "reference reuse",
    "token_aligned_refs": "reference reuse",
    "tab_separators": "schema shortening",
}


@dataclass
class EncodedSession:
    task: str
    payload: str
    bootstrap: str
    used_entries: list[int] = field(default_factory=list)
    handoff_payloads: list[str] = field(default_factory=list)
    handoff_new_entries: list[list[int]] = field(default_factory=list)


class ProtocolError(ValueError):
    pass


# ------------------------------------------------------------------ escaping


def _escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace(BODY_SEPARATOR, "\\;")
        .replace(FIELD_SEPARATOR, "\\p")
    )


def _unescape(value: str) -> str:
    out: list[str] = []
    index = 0
    length = len(value)
    while index < length:
        char = value[index]
        if char != "\\":
            out.append(char)
            index += 1
            continue
        if index + 1 >= length:
            raise ProtocolError("dangling escape character")
        marker = value[index + 1]
        if marker == "\\":
            out.append("\\")
        elif marker == "n":
            out.append("\n")
        elif marker == "r":
            out.append("\r")
        elif marker == "t":
            out.append("\t")
        elif marker == ";":
            out.append(BODY_SEPARATOR)
        elif marker == "p":
            out.append(FIELD_SEPARATOR)
        elif marker == "c":
            out.append(",")
        elif marker == "h":
            out.append("^")
        else:
            raise ProtocolError(f"unknown escape: \\{marker}")
        index += 2
    return "".join(out)


def _escape_listed(value: str) -> str:
    """Escaping for identifiers that live in comma-separated fields."""
    return _escape(value).replace(",", "\\c")


def _escape_id(value: str) -> str:
    """Escaping for the `id^parent` field."""
    return _escape(value).replace("^", "\\h")


def _base36(value: int) -> str:
    if value == 0:
        return "0"
    digits: list[str] = []
    while value:
        digits.append(ALPHABET[value % 36])
        value //= 36
    return "".join(reversed(digits))


# ------------------------------------------------------------- value tables


class _ValueTable:
    """Session-scoped table of repeated string values.

    The encoder and the decoder register values in exactly the same order, so
    no definitions ever have to travel on the wire.
    """

    def __init__(self, min_chars: int, enabled: bool):
        self.min_chars = min_chars
        self.enabled = enabled
        self.by_value: dict[str, int] = {}
        self.values: list[str] = []

    def lookup(self, value: str) -> int | None:
        if not self.enabled:
            return None
        return self.by_value.get(value)

    def register(self, value: str) -> None:
        if not self.enabled or len(value) < self.min_chars:
            return
        if value in self.by_value:
            return
        self.by_value[value] = len(self.values)
        self.values.append(value)

    def resolve(self, index: int) -> str:
        if index >= len(self.values):
            raise ProtocolError(f"value reference ${_base36(index)} is not defined yet")
        return self.values[index]


# ------------------------------------------------------------- body encoding


def _value_to_text(value: Any, declared: Any) -> tuple[str, bool]:
    """Render one body value.

    Returns the text and whether the field needed the JSON escape hatch.  The
    declared default fixes the type, so ordinary strings never pay for quotes.
    """
    if isinstance(declared, bool) and isinstance(value, bool):
        return ("1" if value else "0"), False
    if isinstance(declared, str) and isinstance(value, str):
        return value, False
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False), True


def _text_to_value(text: str, declared: Any, is_json: bool) -> Any:
    if is_json:
        return json.loads(text)
    if isinstance(declared, bool):
        return text == "1"
    return text


#: Inline backreference: `${target:offset:length}`, all base36; `target` is a
#: value-table index or `@` for the current value's already-decoded prefix.
BACKREF = re.compile(r"\{(?:(@|[0-9a-z]+):)?([0-9a-z]+):([0-9a-z]+)\}")
#: Encoder scans at most this many of the most recent registered values.
BACKREF_TARGET_WINDOW = 24


def _find_longest_match(target: str, text: str) -> tuple[int, int, int]:
    """(size, target_offset, text_offset) of the longest common substring."""
    from difflib import SequenceMatcher

    match = SequenceMatcher(None, target, text, autojunk=False).find_longest_match(
        0, len(target), 0, len(text)
    )
    return match.size, match.a, match.b


def _backref_segments(
    chunk: str,
    base: int,
    full: str,
    targets: list[tuple[int, str]],
    min_span: int,
    depth: int = 0,
) -> list[tuple[str, Any]]:
    """Split `chunk` (= `full[base:base+len(chunk)]`) into literals and refs.

    Three match sources, best span wins:
      * an earlier registered value (ref key = its table index)
      * this value's own prefix `full[:base]` (ref key `@`, absolute offset)
      * an internal repeat, found by matching the chunk's left half against its
        right half (also key `@`; the source always precedes the occurrence, so
        the decoder has reconstructed it)
    """
    if len(chunk) < min_span or depth > 24:
        return [("lit", chunk)] if chunk else []

    # (size, key, source_offset, occurrence_in_chunk); `@` offsets are absolute
    # coordinates inside the current value.
    best = (0, None, 0, 0)
    for key, target in targets:
        size, a, b = _find_longest_match(target, chunk)
        if size > best[0]:
            best = (size, key, a, b)
    prefix = full[:base]
    if len(prefix) >= min_span:
        size, a, b = _find_longest_match(prefix, chunk)
        if size > best[0]:
            best = (size, "@", a, b)
    mid = len(chunk) // 2
    if mid >= min_span:
        size, a, b = _find_longest_match(chunk[:mid], chunk[mid:])
        if size > best[0]:
            best = (size, "@", base + a, mid + b)

    size, key, source, occurrence = best
    if key is None or size < min_span:
        return [("lit", chunk)]
    return (
        _backref_segments(chunk[:occurrence], base, full, targets, min_span, depth + 1)
        + [("ref", (key, source, size))]
        + _backref_segments(
            chunk[occurrence + size :], base + occurrence + size, full, targets, min_span, depth + 1
        )
    )


def _ref_text(key: int | str, source: int, size: int) -> str:
    if key == "@":
        # Two-field form: the dominant self-reference drops its target marker.
        return f"{REF_PREFIX}{{{_base36(source)}:{_base36(size)}}}"
    return f"{REF_PREFIX}{{{_base36(key)}:{_base36(source)}:{_base36(size)}}}"


def _wire_literal(text: str) -> str:
    return _escape(text.replace(REF_PREFIX, REF_PREFIX * 2))


#: How many characters a token-aligned ref edge may give back to the literals.
_SNAP_SHIFT = 4
#: Literal context measured around a ref when scoring an edge shift.
_SNAP_CONTEXT = 12


def _snap_ref_edges(
    segments: list[tuple[str, Any]], text: str, min_span: int
) -> list[tuple[str, Any]]:
    """Shift ref-span edges a few characters to land on cheap token boundaries.

    A splice that cuts a word in half forces the tokenizer to spend extra
    tokens on both the literal stub and the re-entry after the ref.  Shrinking
    the span slightly (returning those characters to the literals) is always
    correct — the measured token cost of `literal tail + ref + literal head`
    decides whether any shift is worth it.  Single pass; the segment list is
    rebuilt, never mutated in place.
    """
    from . import tokens as _tokens

    result: list[tuple[str, Any]] = []
    carry = ""  # characters a previous ref's right edge pushed forward
    position = 0

    def emit_literal(extra: str) -> None:
        if not extra:
            return
        if result and result[-1][0] == "lit":
            result[-1] = ("lit", result[-1][1] + extra)
        else:
            result.append(("lit", extra))

    for kind, payload in segments:
        if kind == "lit":
            emit_literal(carry + payload)
            carry = ""
            position += len(payload)
            continue

        key, source, size = payload
        start, end = position, position + size
        position = end
        floor = max(8, min_span - _SNAP_SHIFT)
        left_context = text[max(0, start - _SNAP_CONTEXT) : start]
        right_context = text[end : end + _SNAP_CONTEXT]

        best_cost = None
        best_shift = (0, 0)
        for shift_left in range(_SNAP_SHIFT + 1):
            for shift_right in range(_SNAP_SHIFT + 1):
                new_size = size - shift_left - shift_right
                if new_size < floor:
                    continue
                tail = _wire_literal(left_context + text[start : start + shift_left])
                head = _wire_literal(text[end - shift_right : end] + right_context)
                cost = (
                    _tokens.count(tail)
                    + _tokens.count(_ref_text(key, source + shift_left, new_size))
                    + _tokens.count(head)
                )
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_shift = (shift_left, shift_right)

        shift_left, shift_right = best_shift

        # A ref only stays if it actually beats writing the span as a literal;
        # short spans that tokenize cheaply are not worth the ref syntax.
        literal_cost = _tokens.count(
            _wire_literal(left_context + text[start:end] + right_context)
        )
        if literal_cost <= best_cost:
            emit_literal(carry + text[start:end])
            carry = ""
            continue

        emit_literal(carry + text[start : start + shift_left])
        carry = text[end - shift_right : end] if shift_right else ""
        result.append(("ref", (key, source + shift_left, size - shift_left - shift_right)))

    emit_literal(carry)
    return result


def _backref_wire(text: str, table: _ValueTable, options: ProtocolOptions) -> str:
    """Encode `text` as literals plus backreferences into earlier values."""
    min_span = options.backref_min_span
    recent = [
        (key, target)
        for key, target in list(enumerate(table.values))[-BACKREF_TARGET_WINDOW:]
        if len(target) >= min_span
    ]
    segments = _backref_segments(text, 0, text, recent, min_span)
    if options.token_aligned_refs:
        segments = _snap_ref_edges(segments, text, min_span)
    out: list[str] = []
    for kind, payload in segments:
        if kind == "lit":
            out.append(_wire_literal(payload))
        else:
            key, source, size = payload
            out.append(_ref_text(key, source, size))
    return "".join(out)


def _splice_backrefs(text: str, table: _ValueTable) -> str:
    """Inverse of `_backref_wire`: rebuild the original value."""
    out: list[str] = []
    index = 0
    end = len(text)
    while index < end:
        char = text[index]
        if char != REF_PREFIX:
            out.append(char)
            index += 1
            continue
        if index + 1 < end and text[index + 1] == REF_PREFIX:
            out.append(REF_PREFIX)
            index += 2
            continue
        match = BACKREF.match(text, index + 1)
        if not match:
            raise ProtocolError(f"malformed backreference at {index}: {text[index:index+16]!r}")
        target_key, offset_36, size_36 = match.groups()
        if target_key is None:
            target_key = "@"
        offset, size = int(offset_36, 36), int(size_36, 36)
        if target_key == "@":
            current = "".join(out)
            if offset + size > len(current):
                raise ProtocolError("self backreference beyond the decoded prefix")
            span = current[offset : offset + size]
        else:
            span = table.resolve(int(target_key, 36))[offset : offset + size]
            if len(span) != size:
                raise ProtocolError("backreference beyond its target value")
        out.append(span)
        index = match.end()
    return "".join(out)


def _wire_value(text: str, table: _ValueTable, options: ProtocolOptions | None = None) -> str:
    existing = table.lookup(text)
    if existing is not None:
        return f"{REF_PREFIX}{_base36(existing)}"
    if (
        options is not None
        and options.inline_backrefs
        and len(text) >= options.backref_min_span
    ):
        wire = _backref_wire(text, table, options)
    else:
        wire = _escape(text.replace(REF_PREFIX, REF_PREFIX * 2))
    table.register(text)
    return wire


def _read_value(wire: str, table: _ValueTable, options: ProtocolOptions | None = None) -> str:
    if REF_TOKEN.match(wire):
        return table.resolve(int(wire[1:], 36))
    text = _unescape(wire)
    if options is not None and options.inline_backrefs:
        text = _splice_backrefs(text, table)
    else:
        text = text.replace(REF_PREFIX * 2, REF_PREFIX)
    table.register(text)
    return text


def _encode_body(record: dict[str, Any], options: ProtocolOptions, table: _ValueTable) -> str:
    kind = record["kind"]
    schema = BODY_SCHEMA[kind]
    body = record["body"]
    known = {name for name, _short, _default in schema}

    items: list[str] = []
    positional_open = options.positional_body
    for name, short, default in schema:
        value = body[name]
        if options.omit_defaults and type(value) is type(default) and value == default:
            positional_open = False
            continue
        text, is_json = _value_to_text(value, default)
        wire = _wire_value(text, table, options)
        key = short if options.short_keys else name
        if positional_open and not is_json and not KEYED_ITEM.match(wire):
            items.append(wire)
        else:
            positional_open = False
            items.append(f"{JSON_MARKER if is_json else ''}{key}={wire}")

    for name in sorted(key for key in body if key not in known):
        text = json.dumps(body[name], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        wire = _wire_value(text, table, options)
        items.append(f"{JSON_MARKER}{EXTRA_MARKER}{name}={wire}")

    return BODY_SEPARATOR.join(items)


def _decode_body(kind: str, wire: str, options: ProtocolOptions, table: _ValueTable) -> dict[str, Any]:
    schema = BODY_SCHEMA[kind]
    short_to_name = {short: name for name, short, _default in schema}
    defaults = {name: default for name, _short, default in schema}
    body = default_body(kind)
    if not wire:
        return body

    position = 0
    for item in _split_unescaped(wire, BODY_SEPARATOR):
        match = KEYED_ITEM.match(item)
        if match:
            head = match.group(0)
            raw_key = head[:-1]
            is_json = raw_key.startswith(JSON_MARKER)
            if is_json:
                raw_key = raw_key[1:]
            is_extra = raw_key.startswith(EXTRA_MARKER)
            if is_extra:
                raw_key = raw_key[1:]
            text = _read_value(item[len(head) :], table, options)
            if is_extra:
                body[raw_key] = json.loads(text)
            else:
                name = short_to_name.get(raw_key, raw_key)
                if name not in defaults:
                    raise ProtocolError(f"unknown body key {raw_key!r} for kind {kind}")
                body[name] = _text_to_value(text, defaults[name], is_json)
            position = len(schema)
        else:
            if position >= len(schema):
                raise ProtocolError("positional body field beyond the schema")
            name, _short, default = schema[position]
            body[name] = _text_to_value(_read_value(item, table, options), default, False)
            position += 1
    return body


def _split_unescaped(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\" and index + 1 < length:
            current.append(char)
            current.append(text[index + 1])
            index += 2
            continue
        if char == separator:
            parts.append("".join(current))
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    parts.append("".join(current))
    return parts


# ------------------------------------------------------------------ session


#: Cache of dictionary-free encodings.  The body encoding is by far the most
#: expensive stage (inline backreference search), and within one optimizer run
#: the same session is re-encoded for every grid configuration; the dictionary
#: pass is applied on top and is cheap.  Keyed by task, record count, a content
#: fingerprint, and the encoding-relevant options.
_PLAIN_CACHE: dict[tuple, tuple[str, list[str]]] = {}
_PLAIN_CACHE_LIMIT = 8192


def _plain_encode(records: Sequence[dict[str, Any]], options: ProtocolOptions) -> tuple[str, list[str]]:
    from .canonical import canonical_json

    key = (
        records[0]["task"],
        len(records),
        hash("\n".join(canonical_json(record) for record in records)),
        json.dumps(options.to_json(), sort_keys=True),
    )
    cached = _PLAIN_CACHE.get(key)
    if cached is not None:
        return cached
    header, lines = _encode_lines(records, options)
    if len(_PLAIN_CACHE) >= _PLAIN_CACHE_LIMIT:
        _PLAIN_CACHE.clear()
    _PLAIN_CACHE[key] = (header, lines)
    return header, lines


def encode_session(
    records: Sequence[dict[str, Any]],
    options: ProtocolOptions = ProtocolOptions(),
    dictionary: Dictionary | None = None,
) -> EncodedSession:
    """Encode one task trajectory into a compact payload."""
    if not records:
        return EncodedSession(task="", payload="", bootstrap="")
    task = records[0]["task"]
    header, lines = _plain_encode(records, options)

    if dictionary is None or not len(dictionary):
        return EncodedSession(
            task=task,
            payload="\n".join([header, *lines]),
            bootstrap="",
            used_entries=[],
            handoff_payloads=list(lines),
            handoff_new_entries=[[] for _ in lines],
        )

    seen: set[int] = set()
    substituted_header, header_uses = dictionary.apply(header)
    seen.update(header_uses)
    pending = sorted(header_uses)

    handoff_payloads: list[str] = []
    handoff_new_entries: list[list[int]] = []
    for line in lines:
        substituted, uses = dictionary.apply(line)
        fresh = sorted(set(index for index in uses if index not in seen) | set(pending))
        pending = []
        seen.update(uses)
        handoff_payloads.append(substituted)
        handoff_new_entries.append(fresh)

    payload = "\n".join([substituted_header, *handoff_payloads])
    used_entries = sorted(seen)
    bootstrap = dictionary.bootstrap_text(
        used=used_entries if options.lazy_bootstrap else None,
        compact=options.compact_bootstrap,
    )
    return EncodedSession(
        task=task,
        payload=payload,
        bootstrap=bootstrap,
        used_entries=used_entries,
        handoff_payloads=handoff_payloads,
        handoff_new_entries=handoff_new_entries,
    )


def _encode_lines(
    records: Sequence[dict[str, Any]],
    options: ProtocolOptions,
) -> tuple[str, list[str]]:
    """Dictionary-independent encoding: the header line plus one line per record."""

    task = records[0]["task"]
    agents: list[str] = []
    agent_index: dict[str, int] = {}

    def agent_code(name: str) -> str:
        if name not in agent_index:
            agent_index[name] = len(agents)
            agents.append(name)
        return _base36(agent_index[name])

    table = _ValueTable(options.ref_threshold, options.value_refs)
    lines: list[str] = []
    previous_id = ""
    for index, record in enumerate(records):
        if record["seq"] != index:
            raise ProtocolError("records must be densely ordered by seq before encoding")
        kind_code = KIND_CODES[record["kind"]]
        sender = agent_code(record["from"])
        receiver = agent_code(record["to"])

        identifier = record["id"]
        parent = record["parent"]
        if options.implicit_ids:
            id_part = "" if identifier == f"m{index}" else _escape_id(identifier)
            id_field = id_part if parent == previous_id else f"{id_part}^{_escape_id(parent)}"
        else:
            id_field = f"{_escape_id(identifier)}^{_escape_id(parent)}"

        refs_field = ",".join(_escape_listed(ref) for ref in record["refs"])
        body_field = _encode_body(record, options, table)

        if options.packed_header:
            fields = [f"{kind_code}{sender}{receiver}", id_field, refs_field, body_field]
        else:
            fields = [kind_code, sender, receiver, id_field, refs_field, body_field]
        while len(fields) > 1 and fields[-1] == "":
            fields.pop()
        lines.append(options.field_separator.join(fields))
        previous_id = identifier

    header = "#{}{}{}".format(
        _escape(task), options.field_separator, ",".join(_escape_listed(name) for name in agents)
    )

    return header, lines


def decode_session(
    payload: str,
    options: ProtocolOptions = ProtocolOptions(),
    dictionary: Dictionary | None = None,
) -> list[dict[str, Any]]:
    """Rebuild canonical records from a compact payload."""
    if not payload:
        return []
    if dictionary is not None and len(dictionary):
        payload = dictionary.reverse(payload)

    raw_lines = payload.split("\n")
    header = raw_lines[0]
    if not header.startswith("#"):
        raise ProtocolError("payload is missing its session header")
    task_field, _, agent_field = header[1:].partition(options.field_separator)
    task = _unescape(task_field)
    agents = [_unescape(name) for name in agent_field.split(",")] if agent_field else []

    table = _ValueTable(options.ref_threshold, options.value_refs)
    records: list[dict[str, Any]] = []
    previous_id = ""
    for index, line in enumerate(raw_lines[1:]):
        fields = _split_unescaped(line, options.field_separator)
        if options.packed_header:
            head = fields[0]
            if len(head) != 3:
                raise ProtocolError(f"malformed packed header: {head!r}")
            kind_code, sender, receiver = head[0], head[1], head[2]
            rest = fields[1:]
        else:
            if len(fields) < 3:
                raise ProtocolError(f"malformed record line: {line!r}")
            kind_code, sender, receiver = fields[0], fields[1], fields[2]
            rest = fields[3:]
        rest = rest + [""] * (3 - len(rest))
        id_field, refs_field, body_field = rest[0], rest[1], rest[2]

        kind = CODE_KINDS.get(kind_code)
        if kind is None:
            raise ProtocolError(f"unknown kind code: {kind_code!r}")

        id_part, marker, parent_part = id_field.partition("^")
        identifier = _unescape(id_part) if id_part else f"m{index}"
        if marker:
            parent = _unescape(parent_part)
        else:
            parent = previous_id if options.implicit_ids else ""

        record = {
            "task": task,
            "seq": index,
            "kind": kind,
            "from": agents[int(sender, 36)],
            "to": agents[int(receiver, 36)],
            "id": identifier,
            "parent": parent,
            "refs": [_unescape(ref) for ref in refs_field.split(",")] if refs_field else [],
            "body": _decode_body(kind, body_field, options, table),
        }
        records.append(canonicalize(record))
        previous_id = identifier
    return records


#: Any single-character `$`-reference use; doubled literals also match, which is
#: fine because feature detection is only allowed to over-include, never omit.
_REF_USE = re.compile(r"\$[0-9a-z]")


def session_features(records: Sequence[dict[str, Any]], encoded: EncodedSession) -> dict[str, Any]:
    """What one encoded session actually uses.

    Drives session-adaptive instructions under `minimal_instructions`: a line
    documenting a feature the session never exercises does not have to ship.
    Detection is conservative - it may include a feature that is not really
    used (costing a few tokens) but can never omit one that is.
    """
    payload = encoded.payload
    return {
        "kinds": {record["kind"] for record in records},
        "escapes": "\\" in payload,
        "json_marker": "!" in payload,
        "refs": bool(_REF_USE.search(payload)),
        "dictionary": bool(encoded.used_entries),
    }


def _terse_instructions(
    options: ProtocolOptions,
    dictionary: Dictionary | None,
    features: dict[str, Any] | None,
) -> str:
    """Compressed instruction text, optionally filtered to a session's features."""
    kinds = KINDS if features is None else tuple(k for k in KINDS if k in features["kinds"])

    def used(name: str) -> bool:
        return features is None or bool(features.get(name, True))

    sep = "TAB" if options.tab_separators else "|"
    head = f"KFT{sep}ids{sep}refs{sep}body" if options.packed_header else f"K{sep}F{sep}T{sep}ids{sep}refs{sep}body"
    lines = [
        f"{PROTOCOL_VERSION}. `#task{sep}agents`. Lines `{head}`"
        + (" (TAB=tab char)" if options.tab_separators else "")
        + "; K=kind, F/T=base36 agent index; trailing empties dropped.",
        "K: " + " ".join(f"{KIND_CODES[kind]}={kind}" for kind in kinds) + ".",
        "ids `id^parent`; empty id=m<line#>; no ^: parent=prev line. refs=comma ids.",
    ]
    if options.short_keys:
        # Most short keys are the field's initial, so the legend only has to
        # list field order plus the exceptions, computed from the schema.
        order = "; ".join(
            f"{KIND_CODES[kind]} " + "/".join(name for name, _short, _default in BODY_SCHEMA[kind])
            for kind in kinds
        )
        seen_exceptions: dict[str, str] = {}
        for kind in kinds:
            for name, short, _default in BODY_SCHEMA[kind]:
                if short != name[0]:
                    seen_exceptions[name] = short
        exceptions = ", ".join(f"{short}={name}" for name, short in seen_exceptions.items())
        rule = "key=field initial" + (f" except {exceptions}" if exceptions else "")
        lines.append(f"body `;`-split, fields in order: {order}. {rule}.")
    else:
        lines.append("body `;`-split; keys are full field names.")
    defaults_line = 'omitted field=default ("",[],{},ok,text,0).'
    if used("json_marker"):
        defaults_line += " `!k=`=JSON; `!.k=`=extra JSON."
    if options.positional_body:
        defaults_line += " bare item=next schema field."
    lines.append(defaults_line)
    if used("escapes"):
        lines.append("esc \\\\ \\n \\r \\t \\; \\p=| \\c=, \\h=^.")
    if options.value_refs and used("refs"):
        ref_line = (
            f"$N=Nth distinct {options.ref_threshold}+ char value, first-use order, "
            "base36; $$=literal $."
        )
        if options.inline_backrefs:
            ref_line += (
                " ${o:l}=chars o..o+l-1 of own decoded prefix; "
                "${t:o:l}=same from value t."
            )
        lines.append(ref_line)
    ships_dictionary = (
        dictionary is not None
        and len(dictionary)
        and (features is None or used("dictionary") or not options.lazy_bootstrap)
    )
    if ships_dictionary:
        lines.append(
            f"{dictionary.prefix}+{dictionary.code_width} base36 char(s)=D-block entry, "
            f"code order; {dictionary.prefix * 2}=literal {dictionary.prefix}."
        )
        if options.lazy_bootstrap:
            lines.append(
                "D block: only entries used here, "
                + ("`code` then text." if options.compact_bootstrap else "`code=text`.")
            )
    return "\n".join(lines)


def reconstruction_instructions(
    options: ProtocolOptions,
    dictionary: Dictionary | None,
    features: dict[str, Any] | None = None,
) -> str:
    """The prose a model needs in order to read the payload.

    This text is counted as part of every full-cost number the project reports.
    Under `minimal_instructions` it is compressed and, when `features` from
    `session_features` is given, filtered to what the session actually uses.
    """
    if options.minimal_instructions:
        return _terse_instructions(options, dictionary, features)
    lines = [f"{PROTOCOL_VERSION}. Header `#task|agents`; from/to are base36 agent indexes."]
    if options.packed_header:
        lines.append("Line `KFT|ids|refs|body`: K kind char, F from, T to.")
    else:
        lines.append("Line `K|F|T|ids|refs|body`: K kind char, F from, T to.")
    lines.append(
        "Kinds p=plan m=message c=tool_call r=tool_result s=status a=artifact "
        "v=review e=error f=final."
    )
    lines.append(
        "ids `id^parent`; empty id means m<line index>, absent ^ means parent is the "
        "previous line. refs comma separated. Trailing empty fields dropped."
    )
    lines.append(
        "Body fields `;` separated. Keys: plan g/s/c=goal/steps/constraints; message t=text; "
        "tool_call n/a/i=tool/args/call_id; tool_result i/s/o/e=call_id/status/output/error; "
        "status s/n=state/note; artifact k/m/c=key/media/content; "
        "review v/f/n=verdict/findings/note; error c/m/x=code/message/fatal; "
        "final a/s=answer/status."
    )
    if options.positional_body:
        lines.append("A body field with no `key=` is the next schema field in that order.")
    lines.append(
        'Absent body fields hold defaults ("", [], {}, status/final ok, media text, fatal 0). '
        "`!key=` marks a JSON value, `!.key=` a non-schema JSON field."
    )
    lines.append("Escapes \\\\ \\n \\r \\; \\p=| \\c=, .")
    if options.value_refs:
        lines.append(
            f"`{REF_PREFIX}N` (base36) repeats the Nth distinct body value of at least "
            f"{options.ref_threshold} characters, numbered by first appearance; "
            f"a literal {REF_PREFIX} is doubled."
        )
        if options.inline_backrefs:
            lines.append(
                "`${o:l}` splices characters o through o+l-1 of this value's own "
                "already-decoded prefix; `${t:o:l}` the same from registered value t; "
                "all numbers base36."
            )
    if dictionary is not None and len(dictionary):
        lines.append(
            f"`{dictionary.prefix}` plus {dictionary.code_width} base36 char(s) is a D-block "
            f"entry; a literal {dictionary.prefix} is doubled."
        )
        if options.lazy_bootstrap:
            lines.append(
                "The D block lists only the entries used here, as "
                + ("`code` then text." if options.compact_bootstrap else "`code=text`.")
            )
        else:
            lines.append("The D block lists every entry in code order, one per line.")
    return "\n".join(lines)
