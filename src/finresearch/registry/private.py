"""The private half of the trial ledger (decision 0028 item 19).

A trial on real data is *sealed*: it is recorded in two places.

* The public line in ``registry/trials.jsonl``: ids, fingerprints, universe,
  segment, code commit and time. Its ``metrics`` are empty and
  ``metrics_fingerprint`` stands in for them.
* The private record in the private dataset, at ``<prefix>/T-xxxxxx.json``:
  the same public line, the metrics and the whole standard report.

The private record is written first and the public line second, and only then
may the run show anything (``runner.execute``). A path in the private dataset is
never replaced (``data.store.push``), so a trial id, once taken there, cannot be
taken again, and a second run that raced for it fails before it shows anything.

``check`` compares the two halves. A private record with no public line is a
run that was looked at and then left out of the public ledger; a public line
with no private record, or a record whose metrics or report no longer match the
public fingerprints, has been tampered with. Problems name trial ids only,
never a number from the data (decision 0008).
"""

import json
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from finresearch.core.fingerprint import canonical_json, digest_value
from finresearch.data.store import (
    Limits,
    Remote,
    Sleep,
    StoreError,
    TransientStoreError,
    push,
    with_retries,
)
from finresearch.registry.ledger import ChainError, append_recorded, read_chain
from finresearch.registry.models import TRIAL_ID, TrialRecord
from finresearch.registry.validate import TRIALS, report_problems

PAYLOAD_VERSION = 1


class PrivateLedgerError(RuntimeError):
    """The private ledger cannot be read or written as asked."""


@dataclass(frozen=True)
class Sealed:
    """One private record: the public line, the metrics, and the standard report."""

    trial: TrialRecord
    metrics: dict[str, float]
    report: str

    def to_bytes(self) -> bytes:
        payload = {
            "payload_version": PAYLOAD_VERSION,
            "trial": self.trial.model_dump(mode="json"),
            "metrics": self.metrics,
            "report": self.report,
        }
        return canonical_json(payload) + b"\n"

    @classmethod
    def from_bytes(cls, data: bytes, where: str) -> Sealed:
        try:
            obj: Any = json.loads(data)
        except json.JSONDecodeError as exc:
            raise PrivateLedgerError(f"{where}: not JSON ({exc})") from exc
        if not isinstance(obj, dict) or obj.get("payload_version") != PAYLOAD_VERSION:  # pyright: ignore[reportUnknownMemberType]
            raise PrivateLedgerError(f"{where}: not a version {PAYLOAD_VERSION} private record")
        payload: dict[str, Any] = obj  # pyright: ignore[reportUnknownVariableType]
        metrics, report = payload.get("metrics"), payload.get("report")
        if not isinstance(metrics, dict) or not isinstance(report, str):
            raise PrivateLedgerError(f"{where}: metrics or report missing")
        try:
            trial = TrialRecord.model_validate(payload.get("trial"))
            values = {str(k): float(v) for k, v in metrics.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        except (ValidationError, TypeError, ValueError) as exc:
            raise PrivateLedgerError(f"{where}: malformed record ({type(exc).__name__})") from exc
        return cls(trial, values, report)


@dataclass(frozen=True)
class PrivateLedger:
    """The private records, one file per trial under ``prefix`` in a remote store."""

    remote: Remote
    limits: Limits
    prefix: str
    sleep: Sleep = time.sleep

    def path(self, trial_id: str) -> str:
        return f"{self.prefix}/{trial_id}.json"

    def ids(self) -> list[str]:
        """Every trial id with a private record, in order."""
        listing = self._retry(lambda: self.remote.list(self.prefix))
        pattern = re.compile(rf"{re.escape(self.prefix)}/({TRIAL_ID.pattern})\.json")
        found: list[str] = []
        for path in listing:
            m = pattern.fullmatch(path)
            if m is None:
                raise PrivateLedgerError(f"{path}: not a private trial record")
            found.append(m.group(1))
        return sorted(found)

    def publish(self, entry: Sealed) -> str:
        """Write ``entry``; refused if its trial id is already taken. Returns its path."""
        path = self.path(entry.trial.trial_id)
        with tempfile.TemporaryDirectory(prefix="finresearch-ledger-") as tmp:
            local = Path(tmp) / path
            local.parent.mkdir(parents=True)
            local.write_bytes(entry.to_bytes())
            try:
                push(
                    Path(tmp),
                    self.remote,
                    self.prefix,
                    self.limits,
                    f"ledger: {entry.trial.trial_id}",
                    self.sleep,
                )
            except StoreError as exc:
                raise PrivateLedgerError(
                    f"{entry.trial.trial_id} is already in the private ledger with other content"
                ) from exc
        return path

    def fetch(self, trial_id: str) -> Sealed:
        path = self.path(trial_id)
        try:
            data = self._retry(lambda: self.remote.read(path))
        except StoreError as exc:
            raise PrivateLedgerError(f"{trial_id}: no private record") from exc
        entry = Sealed.from_bytes(data, path)
        if entry.trial.trial_id != trial_id:
            raise PrivateLedgerError(f"{path}: holds {entry.trial.trial_id}")
        return entry

    def _retry[T](self, fn: Callable[[], T]) -> T:
        try:
            return with_retries(fn, self.limits, self.sleep)
        except TransientStoreError as exc:
            raise PrivateLedgerError(f"the private ledger is unreachable ({exc})") from exc


def unsynced(root: Path, ledger: PrivateLedger) -> list[str]:
    """Private records whose public line ``registry/trials.jsonl`` does not have."""
    public = {r.get("trial_id") for r in read_chain(root / TRIALS)}
    return [tid for tid in ledger.ids() if tid not in public]


def restore(root: Path, ledger: PrivateLedger) -> list[str]:
    """Append the public lines of private records the public ledger lacks; returns their ids.

    A run writes its private record before its public line, so a run that stopped
    between the two leaves a record behind. Its public line is in the record; it
    is appended exactly as it was written, and only if it still follows the last
    line of the public ledger.
    """
    missing = unsynced(root, ledger)
    for tid in missing:
        try:
            append_recorded(root / TRIALS, ledger.fetch(tid).trial)
        except ChainError as exc:
            raise PrivateLedgerError(f"{tid}: cannot be appended ({exc})") from exc
    return missing


def check(public: list[TrialRecord], ledger: PrivateLedger) -> list[str]:
    """Both halves of the ledger agree; an empty list means they do."""
    private = ledger.ids()
    lines = {t.trial_id: t for t in public}
    problems = [
        f"{tid}: in the private ledger but not in {TRIALS} (a run left out of the public ledger)"
        for tid in private
        if tid not in lines
    ]
    problems.extend(
        f"{TRIALS}: {t.trial_id} is sealed but has no private record"
        for t in public
        if t.sealed and t.trial_id not in private
    )
    for tid in private:
        if tid in lines:
            try:
                problems.extend(_entry_problems(ledger.fetch(tid), lines[tid], ledger.path(tid)))
            except PrivateLedgerError as exc:
                problems.append(str(exc))
    return problems


def _entry_problems(entry: Sealed, line: TrialRecord, where: str) -> list[str]:
    if not line.sealed:
        return [f"{where}: {line.trial_id}'s public line is not sealed"]
    problems: list[str] = []
    if entry.trial.model_dump(mode="json") != line.model_dump(mode="json"):
        problems.append(f"{where}: the public line differs from {TRIALS}")
    if str(digest_value(entry.metrics)) != line.metrics_fingerprint:
        problems.append(f"{where}: the metrics do not match the metrics fingerprint")
    problems.extend(report_problems(f"{where} (report)", entry.report, line))
    return problems
