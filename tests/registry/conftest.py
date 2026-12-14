"""Builders for small, valid registries in temporary directories."""

import tomllib
from datetime import datetime
from pathlib import Path

import pytest

from finresearch.core.fingerprint import digest_bytes, digest_value
from finresearch.core.provenance import CodeVersion, RunManifest
from finresearch.core.time import format_utc, utc
from finresearch.registry.ledger import append_recorded, next_trial
from finresearch.registry.models import Segment, TrialRecord, Universe, plan_fingerprint
from finresearch.registry.validate import REPORTS
from finresearch.report.standard import Header, render

CARD = """\
id = "H-0001"
title = "Negative dealer gamma raises next-day realised volatility in BTC"
program = "P4"
return_source = "structural_flow"
mechanism = "Dealers short gamma hedge in the direction of the move, amplifying it."
counterparty = "Short-horizon contrarian traders"
why_persistent = "Hedging is a risk-management requirement, not a choice"
why_us = "Daily frequency, small size"
falsification = "No significant difference in next-day realised volatility on the confirmation set"
prior = 0.25
data = ["deribit.book_summary"]
data_level = "L1"
power = "d = 0.5, t >= 3, 80% power: about 240 days"

[scope]
universe = "U1"
instruments = "BTC perpetual"
horizon = "1d"
horizon_days = 1
output = "volatility"

[plan]
metric = "difference in next-day realised volatility"
test = "block bootstrap, block 5 days, two-sided"
controls = ["DVOL level"]
robustness = ["threshold +-20%"]
embargo_days = 1

[plan.exploration]
start = 2026-10-26
end = 2027-06-30

[plan.confirmation]
start = 2027-07-01
end = 2028-02-29

[plan.vault]
start = 2028-03-01
end = 2028-06-30

[[history]]
at = 2026-11-13T04:00:00Z
status = "draft"
"""

SOURCE = """\
id = "deribit.book_summary"
name = "Deribit book summary"
url = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
access = "snapshot"
redownloadable = false
event_time = "time of the request"
available_at = "time of the request"
data_level = "L1"
"""

REGISTERED_AT = "2026-11-20T00:00:00Z"
CONFIG = {"lookback": 20}
BODY = "output\n"  # a stand-in report body; its fingerprint is every test trial's output
OUTPUT = digest_bytes(BODY.encode())
METRICS = {"t": 1.0}


def registered(card: str = CARD, at: str = REGISTERED_AT) -> str:
    fp = plan_fingerprint(tomllib.loads(card)["plan"])
    return card + f'\n[[history]]\nat = {at}\nstatus = "registered"\nplan_fingerprint = "{fp}"\n'


END_OF_EXPLORATION = utc(2027, 6, 30)


def manifest(clock_limit: datetime | None = END_OF_EXPLORATION, dirty: bool = False) -> RunManifest:
    return RunManifest(
        code=CodeVersion("a" * 40, dirty=dirty),
        environment=digest_bytes(b"environment"),
        config=digest_value(CONFIG),
        data={"deribit.book_summary": digest_bytes(b"data")},
        seed=0,
        clock_limit=clock_limit,
    )


def write_registry(root: Path, card: str | None = CARD, source: str | None = SOURCE) -> Path:
    for sub in ("hypotheses", "relations", "sources"):
        (root / "registry" / sub).mkdir(parents=True, exist_ok=True)
    if card is not None:
        (root / "registry/hypotheses/H-0001.toml").write_text(card, encoding="utf-8")
    if source is not None:
        (root / "registry/sources/deribit.book_summary.toml").write_text(source, encoding="utf-8")
    return root


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return write_registry(tmp_path)


def write_report(root: Path, trial: TrialRecord, body: str = BODY) -> Path:
    """The standard report the run framework would have written next to ``trial``."""
    header = Header(
        trial_id=trial.trial_id,
        recorded_at=format_utc(trial.recorded_at),
        hypothesis=trial.hypothesis,
        segment=str(trial.segment),
        result_fingerprint=trial.result_fingerprint,
        output_fingerprint=trial.output_fingerprint,
    )
    path = root / REPORTS / f"{trial.trial_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(header, body), encoding="utf-8")
    return path


def append_sealed(
    path: Path,
    *,
    segment: Segment,
    recorded_at: datetime,
    clock_limit: datetime | None = END_OF_EXPLORATION,
    hypothesis: str = "H-0001",
    vault_approval: str | None = None,
    metrics: dict[str, float] = METRICS,
    universe: Universe = Universe.U1,
) -> TrialRecord:
    """A trial on real data as the run framework records it: metrics private, fingerprint public."""
    trial = next_trial(
        path,
        hypothesis=hypothesis,
        segment=segment,
        manifest=manifest(clock_limit=clock_limit),
        config=CONFIG,
        metrics={},
        output_fingerprint=OUTPUT,
        recorded_at=recorded_at,
        vault_approval=vault_approval,
        universe=universe,
        metrics_fingerprint=digest_value(metrics),
    )
    append_recorded(path, trial)
    return trial
