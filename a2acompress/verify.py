"""Correctness gate.

A configuration is only allowed into the results table if it passes here.  The
test is deliberately strict: encode a session, decode it back, and require the
canonical JSON of every record to match byte for byte.

Three failure modes reject a strategy outright:

* **lossy round trip** - the decoded canonical JSON differs by even one byte
* **ambiguous reference** - a `$n` value reference or `~n` dictionary
  placeholder that does not resolve.  Both raise rather than guessing, so an
  unresolvable reference is a rejection, never a silently wrong record.
* **dictionary that is not actually required** - if a payload uses dictionary
  entries but decodes to the identical result without the dictionary, the
  dictionary is dead weight that full-cost accounting is still charging for.

A payload that does use its dictionary cannot be read without it, which is
exactly why the dictionary is shipped with every session and counted in full
cost; `costs.py` never compares a payload against a baseline while leaving the
material needed to decode it out of the total.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .canonical import canonical_json
from .dictionary import Dictionary
from .protocol import ProtocolOptions, decode_session, encode_session


@dataclass
class VerificationFailure:
    task: str
    reason: str
    detail: str = ""

    def to_json(self) -> dict[str, str]:
        return {"task": self.task, "reason": self.reason, "detail": self.detail[:400]}


@dataclass
class VerificationResult:
    sessions: int
    records: int
    failures: list[VerificationFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_json(self) -> dict[str, Any]:
        return {
            "sessions": self.sessions,
            "records": self.records,
            "lossless": self.ok,
            "failures": [failure.to_json() for failure in self.failures],
        }


def verify_session(
    records: Sequence[dict[str, Any]],
    options: ProtocolOptions,
    dictionary: Dictionary | None = None,
    check_dictionary_requirement: bool = True,
) -> list[VerificationFailure]:
    task = records[0]["task"] if records else ""
    failures: list[VerificationFailure] = []
    try:
        encoded = encode_session(records, options, dictionary)
        decoded = decode_session(encoded.payload, options, dictionary)
    except Exception as error:  # noqa: BLE001 - any failure disqualifies the config
        return [VerificationFailure(task, "encode_or_decode_raised", f"{type(error).__name__}: {error}")]

    if len(decoded) != len(records):
        failures.append(
            VerificationFailure(task, "record_count_mismatch", f"{len(decoded)} != {len(records)}")
        )
        return failures

    for original, restored in zip(records, decoded):
        expected = canonical_json(original)
        actual = canonical_json(restored)
        if expected != actual:
            failures.append(
                VerificationFailure(
                    task,
                    "canonical_mismatch",
                    f"seq={original['seq']} expected={expected[:160]} actual={actual[:160]}",
                )
            )
            break

    if check_dictionary_requirement and dictionary is not None and len(dictionary) and encoded.used_entries:
        # A payload that used the dictionary must not silently decode without it.
        try:
            without = decode_session(encoded.payload, options, None)
        except Exception:  # noqa: BLE001 - failing loudly is the correct behaviour
            without = None
        if without is not None and [canonical_json(item) for item in without] == [
            canonical_json(item) for item in records
        ]:
            failures.append(
                VerificationFailure(task, "dictionary_not_required", "payload decoded identically without its dictionary")
            )
    return failures


def verify_corpus(
    sessions: Sequence[Sequence[dict[str, Any]]],
    options: ProtocolOptions,
    dictionary: Dictionary | None = None,
    stop_after: int = 5,
) -> VerificationResult:
    result = VerificationResult(sessions=len(sessions), records=sum(len(item) for item in sessions))
    for records in sessions:
        if not records:
            continue
        result.failures.extend(verify_session(records, options, dictionary))
        if len(result.failures) >= stop_after:
            break
    return result
