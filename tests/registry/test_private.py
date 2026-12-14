"""The private half of the trial ledger (decision 0028 item 19), against a local directory."""

from pathlib import Path

import pytest

from finresearch.core.time import format_utc, utc
from finresearch.data.store import DirectoryRemote, Limits
from finresearch.registry.ledger import read_chain
from finresearch.registry.models import Segment, TrialRecord
from finresearch.registry.private import (
    PrivateLedger,
    PrivateLedgerError,
    Sealed,
    check,
    restore,
    unsynced,
)
from finresearch.registry.validate import TRIALS
from finresearch.report.standard import Header, render
from tests.registry.conftest import BODY, METRICS, append_sealed

LIMITS = Limits(
    max_files_per_commit=50, max_entries_per_folder=9000, retries=0, retry_wait_seconds=0
)
PREFIX = "ledger/trials"
HIDDEN = (
    "in the private ledger but not in registry/trials.jsonl (a run left out of the public ledger)"
)


def _report(trial: TrialRecord, body: str = BODY) -> str:
    header = Header(
        trial_id=trial.trial_id,
        recorded_at=format_utc(trial.recorded_at),
        hypothesis=trial.hypothesis,
        segment=str(trial.segment),
        result_fingerprint=trial.result_fingerprint,
        output_fingerprint=trial.output_fingerprint,
    )
    return render(header, body)


@pytest.fixture
def ledger(tmp_path: Path) -> PrivateLedger:
    return PrivateLedger(DirectoryRemote(tmp_path / "private"), LIMITS, PREFIX)


def _record(root: Path, ledger: PrivateLedger, day: int, publish: bool = True) -> TrialRecord:
    """A sealed run as the framework records it: private record first, then the public line."""
    trial = append_sealed(
        root / TRIALS, segment=Segment.EXPLORATION, recorded_at=utc(2026, 11, day)
    )
    if publish:
        ledger.publish(Sealed(trial, METRICS, _report(trial)))
    return trial


def _public(root: Path) -> list[TrialRecord]:
    return [TrialRecord.model_validate(r) for r in read_chain(root / TRIALS)]


def test_a_record_round_trips_and_its_path_is_fixed(tmp_path: Path, ledger: PrivateLedger) -> None:
    trial = _record(tmp_path, ledger, 14)
    assert ledger.ids() == ["T-000001"]
    assert (tmp_path / "private" / PREFIX / "T-000001.json").is_file()
    entry = ledger.fetch("T-000001")
    assert entry == Sealed(trial, METRICS, _report(trial))
    assert check(_public(tmp_path), ledger) == []


def test_a_trial_id_is_never_taken_twice(tmp_path: Path, ledger: PrivateLedger) -> None:
    trial = _record(tmp_path, ledger, 14)
    other = Sealed(trial, {"t": 9.9}, _report(trial))  # a second run that raced for T-000001
    with pytest.raises(PrivateLedgerError, match="already in the private ledger"):
        ledger.publish(other)
    assert ledger.fetch("T-000001").metrics == METRICS
    ledger.publish(Sealed(trial, METRICS, _report(trial)))  # the same bytes again: harmless


def test_a_run_left_out_of_the_public_ledger_is_caught(
    tmp_path: Path, ledger: PrivateLedger
) -> None:
    _record(tmp_path, ledger, 14)
    (tmp_path / TRIALS).write_bytes(b"")  # looked at the result, then dropped the public line
    assert unsynced(tmp_path, ledger) == ["T-000001"]
    assert check([], ledger) == [f"T-000001: {HIDDEN}"]


def test_a_sealed_line_without_its_record_is_caught(tmp_path: Path, ledger: PrivateLedger) -> None:
    _record(tmp_path, ledger, 14, publish=False)
    assert check(_public(tmp_path), ledger) == [
        f"{TRIALS}: T-000001 is sealed but has no private record"
    ]


def test_edited_metrics_or_report_are_caught(tmp_path: Path, ledger: PrivateLedger) -> None:
    trial = _record(tmp_path, ledger, 14)
    path = tmp_path / "private" / PREFIX / "T-000001.json"
    path.write_bytes(Sealed(trial, {"t": 4.2}, _report(trial)).to_bytes())
    where = f"{PREFIX}/T-000001.json"
    assert check(_public(tmp_path), ledger) == [
        f"{where}: the metrics do not match the metrics fingerprint"
    ]
    path.write_bytes(Sealed(trial, METRICS, _report(trial, "edited\n")).to_bytes())
    assert check(_public(tmp_path), ledger) == [
        f"{where} (report): body does not match the output fingerprint (was it edited?)"
    ]


def test_a_record_whose_public_line_differs_is_caught(
    tmp_path: Path, ledger: PrivateLedger
) -> None:
    trial = _record(tmp_path, ledger, 14)
    forged = trial.model_copy(update={"recorded_at": utc(2026, 11, 1)})  # backdated
    path = tmp_path / "private" / PREFIX / "T-000001.json"
    path.write_bytes(Sealed(forged, METRICS, _report(forged)).to_bytes())
    assert check(_public(tmp_path), ledger) == [
        f"{PREFIX}/T-000001.json: the public line differs from {TRIALS}"
    ]


def test_strays_and_malformed_records_are_refused(tmp_path: Path, ledger: PrivateLedger) -> None:
    _record(tmp_path, ledger, 14)
    path = tmp_path / "private" / PREFIX / "T-000001.json"
    path.write_bytes(b'{"payload_version": 1}')
    assert check(_public(tmp_path), ledger) == [
        f"{PREFIX}/T-000001.json: metrics or report missing"
    ]
    (tmp_path / "private" / PREFIX / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(PrivateLedgerError, match="not a private trial record"):
        ledger.ids()


def test_restore_appends_the_recorded_public_line(tmp_path: Path, ledger: PrivateLedger) -> None:
    _record(tmp_path, ledger, 14)
    written = (tmp_path / TRIALS).read_bytes()
    (tmp_path / TRIALS).write_bytes(b"")  # a run that stopped between its two writes
    assert restore(tmp_path, ledger) == ["T-000001"]
    assert (tmp_path / TRIALS).read_bytes() == written
    assert restore(tmp_path, ledger) == []
    assert check(_public(tmp_path), ledger) == []


def test_restore_refuses_a_line_that_no_longer_follows(
    tmp_path: Path, ledger: PrivateLedger
) -> None:
    _record(tmp_path, ledger, 14)
    _record(tmp_path, ledger, 16)
    (tmp_path / TRIALS).write_bytes(b"")
    append_sealed(tmp_path / TRIALS, segment=Segment.EXPLORATION, recorded_at=utc(2026, 11, 15))
    with pytest.raises(PrivateLedgerError, match="T-000002: cannot be appended"):
        restore(tmp_path, ledger)  # T-000002 was written after another T-000001
    assert check(_public(tmp_path), ledger) == [
        f"T-000002: {HIDDEN}",
        f"{PREFIX}/T-000001.json: the public line differs from {TRIALS}",
    ]
