"""The thin slice end to end, and the Phase 1.6 acceptance checks (docs/roadmap.md).

Each test builds a small git repository holding the real H-0001 card, its
source entry and the real lock file, then drives the run framework in it.
"""

import json
import shutil
import subprocess
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from finresearch import cli, runner
from finresearch.cli import main
from finresearch.core.fingerprint import digest_value
from finresearch.core.time import utc
from finresearch.data.pit import (
    LookaheadError,
    NotRegisteredError,
    PointInTime,
    VaultSealedError,
)
from finresearch.data.store import DirectoryRemote, Limits, StoreError
from finresearch.data.table import PitTable
from finresearch.registry.appendonly import check_append_only, check_commits
from finresearch.registry.ledger import read_chain
from finresearch.registry.models import RefusalKind, Segment, TrialRecord
from finresearch.registry.private import PrivateLedger, restore
from finresearch.registry.private import check as check_private
from finresearch.registry.validate import REFUSALS, REPORTS, TRIALS, check
from finresearch.report.standard import parse
from finresearch.runner import RunError, RunOutput, execute, record, reproduce
from finresearch.studies import STUDIES
from finresearch.studies.base import Study, StudyResult
from finresearch.studies.thin_slice import INDICATOR, SOURCE
from finresearch.studies.thin_slice import compute as thin_slice
from tests.registry.conftest import registered

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "registry/hypotheses/H-0001.toml"
GIT = shutil.which("git") or "git"
NOW = utc(2026, 11, 13, 12)


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(  # noqa: S603 - test helper with fixed arguments
        [GIT, "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel in ("registry/hypotheses/H-0001.toml", "registry/sources/synthetic.thin_slice.toml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, root / rel)
    shutil.copy(REPO / "uv.lock", root / "uv.lock")
    _git(root, "init", "-q")
    _commit(root, "thin slice")
    return root


def _run(root: Path, tmp: Path, segment: Segment = Segment.EXPLORATION) -> RunOutput:
    work = tmp / f"work-{len(list(tmp.glob('work-*')))}"
    return execute(root, "thin_slice", "H-0001", segment, work=work, now=NOW, recorded_at=NOW)


def _refusals(root: Path) -> list[dict[str, Any]]:
    return read_chain(root / REFUSALS)


def _swap_study(monkeypatch: pytest.MonkeyPatch, compute: Any) -> None:  # noqa: ANN401
    monkeypatch.setitem(STUDIES, "thin_slice", Study("thin_slice", (SOURCE,), compute))


# ---------------------------------------------------------------- the slice itself


def test_a_run_from_a_blank_state_is_deterministic(repo: Path, tmp_path: Path) -> None:
    a, b = _run(repo, tmp_path), _run(repo, tmp_path)
    assert a.summary() == b.summary()
    assert a.manifest.reproducible
    assert a.manifest.clock_limit == utc(2011, 12, 31, 23, 59, 59, 999_999)
    assert sorted(a.manifest.data) == ["synthetic.indicator", "synthetic.returns"]


def test_the_door_keeps_the_revision_out(repo: Path, tmp_path: Path) -> None:
    m = _run(repo, tmp_path).metrics
    assert m["pairs"] == 141  # decisions 2000-03 .. 2011-11, all returns public by 2011-12-31
    assert m["pairs_differing"] == m["pairs"]  # every decision saw the first release
    assert m["corr_pit_low"] <= m["theory_pit"] <= m["corr_pit_high"]
    assert m["theory_pit"] == pytest.approx(0.5 / (1.25 * 1.64) ** 0.5)
    assert m["theory_revised"] == pytest.approx(0.5 / 1.25**0.5)
    assert m["corr_revised"] > m["corr_pit"]  # the naive backtest flatters the signal


def test_record_writes_the_ledger_and_the_report(repo: Path, tmp_path: Path) -> None:
    out = _run(repo, tmp_path)
    trial, path = record(repo, out, NOW)
    assert (trial.trial_id, path) == ("T-000001", repo / REPORTS / "T-000001.md")
    header, body = parse(path.read_text(encoding="utf-8"))
    assert (header.trial_id, header.output_fingerprint) == ("T-000001", trial.output_fingerprint)
    assert body == out.body
    assert trial.config == out.config
    assert check(repo) == []


def test_uncommitted_changes_cannot_be_recorded(repo: Path, tmp_path: Path) -> None:
    (repo / "notes.txt").write_text("work in progress", encoding="utf-8")
    out = _run(repo, tmp_path)
    assert not out.manifest.reproducible
    with pytest.raises(RunError, match="uncommitted"):
        record(repo, out, NOW)
    assert not (repo / TRIALS).exists()


def test_the_study_may_only_read_declared_sources(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        STUDIES, "thin_slice", Study("thin_slice", (SOURCE, "other.source"), thin_slice)
    )
    with pytest.raises(RunError, match="does not declare"):
        _run(repo, tmp_path)


# ---------------------------------------------------------------- acceptance: lookahead


def peek_after_the_decision(pit: PointInTime, config: Mapping[str, Any]) -> StudyResult:
    """Lookahead written into research code: at each decision, read next month's data."""
    for decision in sorted(r["event_time"] for r in pit.latest("synthetic.returns").rows()):
        pit.view(decision).as_of(INDICATOR, decision + timedelta(days=31))
    return thin_slice(pit, config)


def test_lookahead_code_fails_and_is_recorded(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _swap_study(monkeypatch, peek_after_the_decision)
    with pytest.raises(LookaheadError):
        _run(repo, tmp_path)
    (refusal,) = _refusals(repo)
    assert (refusal["kind"], refusal["study"]) == (RefusalKind.LOOKAHEAD, "thin_slice")
    assert refusal["commit"] == _git(repo, "rev-parse", "HEAD")
    assert check(repo) == []
    assert not (repo / TRIALS).exists()  # nothing was disclosed, nothing was recorded as a trial


# ---------------------------------------------------------------- acceptance: the vault


def query_the_vault(pit: PointInTime, config: Mapping[str, Any]) -> StudyResult:
    pit.as_of(INDICATOR, utc(2018, 6, 1))  # inside the vault (2017-01-01 .. 2019-12-31)
    return thin_slice(pit, config)


def test_a_query_past_the_vault_boundary_fails_and_is_recorded(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _swap_study(monkeypatch, query_the_vault)
    with pytest.raises(LookaheadError, match="2018-06-01"):
        _run(repo, tmp_path)
    assert [r["kind"] for r in _refusals(repo)] == [RefusalKind.LOOKAHEAD]


def test_the_vault_segment_needs_the_owners_approval(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(NotRegisteredError):
        _run(repo, tmp_path, Segment.CONFIRMATION)
    (repo / "registry/hypotheses/H-0001.toml").write_text(
        registered(CARD.read_text(encoding="utf-8")), encoding="utf-8"
    )
    with pytest.raises(VaultSealedError, match="has not approved"):
        _run(repo, tmp_path, Segment.VAULT)
    kinds = [r["kind"] for r in _refusals(repo)]
    assert kinds == [RefusalKind.NOT_REGISTERED, RefusalKind.VAULT_SEALED]
    assert check(repo) == []


def test_the_command_line_reports_a_refusal(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _swap_study(monkeypatch, query_the_vault)
    args = ["run", "--study", "thin_slice", "--hypothesis", "H-0001", "--segment", "exploration"]
    assert main([*args, "--root", str(repo)]) == 2
    printed = capsys.readouterr().out
    assert "refused:" in printed
    assert "recorded as Q-000001" in printed


# ---------------------------------------------------------------- acceptance: the ledger


@pytest.fixture
def recorded(repo: Path, tmp_path: Path) -> tuple[Path, str, TrialRecord]:
    trial, _ = record(repo, _run(repo, tmp_path), NOW)
    return repo, _commit(repo, "record T-000001"), trial


def test_deleting_a_ledger_entry_fails_the_checks(recorded: tuple[Path, str, TrialRecord]) -> None:
    root, base, _ = recorded
    (root / TRIALS).write_bytes(b"")
    assert "reports/T-000001.md: no trial T-000001 in the ledger" in check(root)
    assert any("changed or removed" in p for p in check_append_only(root, base))


def test_editing_a_report_fails_the_checks(recorded: tuple[Path, str, TrialRecord]) -> None:
    root, _, _ = recorded
    path = root / REPORTS / "T-000001.md"
    path.write_text(path.read_text(encoding="utf-8").replace("0.363", "0.400"), encoding="utf-8")
    assert check(root) == [
        f"{REPORTS}/T-000001.md: body does not match the output fingerprint (was it edited?)"
    ]
    path.unlink()
    assert check(root) == [f"{REPORTS}/T-000001.md: missing (every trial has a standard report)"]


# ---------------------------------------------------------------- acceptance: reproduction


def _in_process(_worktree: Path, args: list[str]) -> None:
    assert main(args) == 0


def test_a_recorded_trial_reproduces(recorded: tuple[Path, str, TrialRecord]) -> None:
    root, _, trial = recorded
    assert reproduce(root, trial, _in_process) == []
    assert _git(root, "worktree", "list").count("\n") == 0  # the worktree is cleaned up


def test_a_different_result_is_reported(recorded: tuple[Path, str, TrialRecord]) -> None:
    root, _, trial = recorded
    forged = trial.model_copy(update={"output_fingerprint": "sha256:" + "0" * 64})
    assert reproduce(root, forged, _in_process) == ["T-000001: output_fingerprint differs on rerun"]


def test_recorded_commits_must_stay_in_history(repo: Path, tmp_path: Path) -> None:
    main_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "notes.txt").write_text("a commit that will be squashed away", encoding="utf-8")
    _commit(repo, "side work")
    record(repo, _run(repo, tmp_path), NOW)
    ledger = (repo / TRIALS).read_bytes()
    report = (repo / REPORTS / "T-000001.md").read_bytes()
    _git(repo, "stash", "-q", "--include-untracked")
    _git(repo, "checkout", "-q", main_branch)
    (repo / TRIALS).write_bytes(ledger)  # what a squash merge leaves behind
    (repo / REPORTS).mkdir()
    (repo / REPORTS / "T-000001.md").write_bytes(report)
    _commit(repo, "squashed")
    (problem,) = check_commits(repo)
    assert "is not in this history" in problem
    assert check_commits(tmp_path / "missing") == []


def test_the_run_command_writes_a_summary(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--hypothesis", "H-0001", "--segment", "exploration", "--root", str(repo)]
    assert main([*args, "--study", "thin_slice", "--json-out", str(out)]) == 0
    summary = json.loads(out.read_bytes())
    assert summary["result_fingerprint"] == str(_run(repo, tmp_path).manifest.fingerprint)
    assert main([*args, "--study", "nope"]) == 1


# ---------------------------------------------------------------- real data (decision 0028)
#
# The thin slice made to count as real data: its source entry points at a non-synthetic
# URL, so the run treats it as it would any real source. The adapter still generates the
# data, so these tests stay offline; a local directory stands in for the private dataset.

LIMITS = Limits(
    max_files_per_commit=50, max_entries_per_folder=9000, retries=0, retry_wait_seconds=0
)
PREFIX = "ledger/trials"
SOURCE_ENTRY = "registry/sources/synthetic.thin_slice.toml"


@pytest.fixture
def real(repo: Path, tmp_path: Path) -> tuple[Path, PrivateLedger]:
    entry = repo / SOURCE_ENTRY
    text = entry.read_text(encoding="utf-8").replace("synthetic://thin-slice", "https://x.invalid")
    entry.write_text(text, encoding="utf-8")
    _commit(repo, "serve the thin slice as if it were real data")
    return repo, PrivateLedger(DirectoryRemote(tmp_path / "private"), LIMITS, PREFIX)


def _real_run(
    real: tuple[Path, PrivateLedger],
    tmp: Path,
    segment: Segment = Segment.EXPLORATION,
    reproducing: str | None = None,
    recorded_at: datetime = NOW,
) -> RunOutput:
    root, ledger = real
    work = tmp / f"work-{len(list(tmp.glob('work-*')))}"
    return execute(
        root,
        "thin_slice",
        "H-0001",
        segment,
        work=work,
        now=NOW,
        recorded_at=recorded_at,
        private=lambda: ledger,
        reproducing=reproducing,
    )


def _no_compute(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail the test if the run fetches or computes anything."""
    calls: list[str] = []

    def build(*_: object) -> list[PitTable]:
        calls.append("build_tables")
        raise AssertionError("data was read")

    monkeypatch.setattr(runner, "build_tables", build)
    return calls


def test_a_run_on_real_data_records_itself_before_it_returns(
    real: tuple[Path, PrivateLedger], tmp_path: Path
) -> None:
    root, ledger = real
    out = _real_run(real, tmp_path)
    assert out.sealed
    assert (out.metrics, out.body) == ({}, "")  # nothing to print
    assert out.trial is not None
    assert out.trial.trial_id == "T-000001"
    assert out.private_path == f"{PREFIX}/T-000001.json"
    assert "metrics" not in out.summary()
    (line,) = read_chain(root / TRIALS)
    assert line["metrics"] == {}
    assert line["universe"] == "synthetic"
    assert line["metrics_fingerprint"] == str(out.metrics_fingerprint)
    entry = ledger.fetch("T-000001")
    assert entry.trial == out.trial
    assert entry.metrics["pairs"] == 141  # the same numbers as on synthetic data, kept privately
    assert str(digest_value(entry.metrics)) == line["metrics_fingerprint"]
    assert not (root / REPORTS).exists()  # the report is private too
    assert check(root) == []
    assert check_private([TrialRecord.model_validate(line)], ledger) == []
    with pytest.raises(RunError, match="records itself"):
        record(root, out, NOW)


def test_a_failing_study_shows_no_message_on_real_data(
    real: tuple[Path, PrivateLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger = real

    def leak(pit: PointInTime, config: Mapping[str, Any]) -> StudyResult:
        pairs = thin_slice(pit, config).metrics["pairs"]
        raise ValueError(f"pairs = {pairs}")  # a result smuggled out in an error message

    _swap_study(monkeypatch, leak)
    with pytest.raises(RunError, match=r"failed on real data \(ValueError\)") as info:
        _real_run(real, tmp_path)
    assert "141" not in str(info.value)
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__
    assert ledger.ids() == []
    assert not (root / TRIALS).exists()


def test_a_dirty_tree_is_refused_before_any_data_is_read(
    real: tuple[Path, PrivateLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger = real
    calls = _no_compute(monkeypatch)
    (root / "notes.txt").write_text("an edit to the study, not yet committed", encoding="utf-8")
    with pytest.raises(RunError, match="uncommitted changes"):
        _real_run(real, tmp_path)
    assert calls == []
    assert ledger.ids() == []
    assert not (root / TRIALS).exists()


def test_a_run_on_real_data_needs_the_private_ledger(
    real: tuple[Path, PrivateLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = real
    calls = _no_compute(monkeypatch)
    with pytest.raises(RunError, match="needs the private ledger"):
        execute(
            root,
            "thin_slice",
            "H-0001",
            Segment.EXPLORATION,
            work=tmp_path,
            now=NOW,
            recorded_at=NOW,
        )

    def unavailable() -> PrivateLedger:
        raise StoreError("set HF_TOKEN (a GitHub Secret) and HF_DATASET (a GitHub Variable)")

    with pytest.raises(RunError, match="private ledger is not available"):
        execute(
            root,
            "thin_slice",
            "H-0001",
            Segment.EXPLORATION,
            work=tmp_path,
            now=NOW,
            recorded_at=NOW,
            private=unavailable,
        )
    assert calls == []


def test_a_hidden_run_stops_every_new_run(
    real: tuple[Path, PrivateLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger = real
    _real_run(real, tmp_path)
    (root / TRIALS).unlink()  # the result was seen; the public line is thrown away
    calls = _no_compute(monkeypatch)
    with pytest.raises(RunError, match="the private ledger has T-000001"):
        _real_run(real, tmp_path)
    assert calls == []
    assert restore(root, ledger) == ["T-000001"]
    assert check(root) == []


def test_a_run_that_loses_the_race_for_its_id_shows_nothing(
    real: tuple[Path, PrivateLedger], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger = real
    other = tmp_path / "other"
    shutil.copytree(root, other)  # a second checkout, running at the same time

    raced: list[bool] = []

    def compute_while_the_other_records(pit: PointInTime, config: Mapping[str, Any]) -> StudyResult:
        if not raced:  # the other checkout takes T-000001 while this one computes
            raced.append(True)
            _real_run((other, ledger), tmp_path, recorded_at=NOW + timedelta(seconds=1))
        return thin_slice(pit, config)

    _swap_study(monkeypatch, compute_while_the_other_records)
    with pytest.raises(RunError, match="T-000001 is already in the private ledger"):
        _real_run(real, tmp_path)
    assert not (root / TRIALS).exists()
    assert ledger.ids() == ["T-000001"]


def test_the_command_line_prints_no_metrics_on_real_data(
    real: tuple[Path, PrivateLedger],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, ledger = real
    monkeypatch.setattr(cli, "_private_ledger", lambda: ledger)
    out = tmp_path / "run.json"
    args = ["run", "--study", "thin_slice", "--hypothesis", "H-0001", "--segment", "exploration"]
    assert main([*args, "--root", str(root), "--json-out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "recorded T-000001" in printed
    assert f"private record: {PREFIX}/T-000001.json" in printed
    for name in ledger.fetch("T-000001").metrics:
        assert f"{name}:" not in printed
    assert "metrics" not in json.loads(out.read_bytes())


def test_ledger_show_refuses_inside_github_actions(
    real: tuple[Path, PrivateLedger],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, ledger = real
    _real_run(real, tmp_path)
    monkeypatch.setattr(cli, "_private_ledger", lambda: ledger)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert main(["ledger", "show", "T-000001"]) == 1
    assert "pairs:" not in capsys.readouterr().out
    monkeypatch.delenv("GITHUB_ACTIONS")
    assert main(["ledger", "show", "T-000001"]) == 0
    assert "pairs: 141" in capsys.readouterr().out
    assert main(["ledger", "check", "--root", str(root)]) == 0
    assert "private ledger: ok" in capsys.readouterr().out


def test_ledger_check_and_restore_on_the_command_line(
    real: tuple[Path, PrivateLedger],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, ledger = real
    _real_run(real, tmp_path)
    (root / TRIALS).unlink()
    monkeypatch.setattr(cli, "_private_ledger", lambda: ledger)
    assert main(["ledger", "check", "--root", str(root)]) == 1
    assert "T-000001: in the private ledger but not in" in capsys.readouterr().out
    assert main(["ledger", "restore", "--root", str(root)]) == 0
    assert main(["ledger", "check", "--root", str(root)]) == 0


# ---------------------------------------------------------------- reproducing a sealed trial


@pytest.fixture
def sealed(
    real: tuple[Path, PrivateLedger], tmp_path: Path
) -> tuple[Path, PrivateLedger, TrialRecord]:
    root, ledger = real
    trial = _real_run(real, tmp_path).trial
    assert trial is not None
    _commit(root, "record T-000001")
    return root, ledger, trial


def test_a_sealed_trial_reproduces_without_being_recorded_again(
    sealed: tuple[Path, PrivateLedger, TrialRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger, trial = sealed
    monkeypatch.setattr(cli, "_private_ledger", lambda: ledger)
    before = (root / TRIALS).read_bytes()
    assert reproduce(root, trial, _in_process) == []
    assert (root / TRIALS).read_bytes() == before
    assert ledger.ids() == ["T-000001"]
    forged = trial.model_copy(update={"metrics_fingerprint": "sha256:" + "0" * 64})
    assert reproduce(root, forged, _in_process) == [
        "T-000001: metrics_fingerprint differs on rerun"
    ]


def test_reproducing_is_no_way_to_rerun_something_else(
    sealed: tuple[Path, PrivateLedger, TrialRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ledger, trial = sealed
    calls = _no_compute(monkeypatch)
    with pytest.raises(RunError, match="T-000009: no private record"):
        _real_run((root, ledger), tmp_path, reproducing="T-000009")
    # the next commit, which records T-000001, may change the code as well: refused
    with pytest.raises(RunError, match="check that commit out first"):
        _real_run((root, ledger), tmp_path, reproducing=trial.trial_id)
    _git(root, "checkout", "-q", trial.manifest["code"]["commit"])
    with pytest.raises(RunError, match="not a run of thin_slice for H-0001 on confirmation"):
        _real_run((root, ledger), tmp_path, Segment.CONFIRMATION, reproducing=trial.trial_id)
    assert calls == []


def test_reproducing_is_for_sealed_trials_only(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(RunError, match="for sealed trials"):
        execute(
            repo,
            "thin_slice",
            "H-0001",
            Segment.EXPLORATION,
            work=tmp_path,
            now=NOW,
            recorded_at=NOW,
            reproducing="T-000001",
        )
