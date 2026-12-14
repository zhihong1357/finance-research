"""Load the whole registry and check it, including the protocol rules that span files.

``check(root)`` returns a list of problems; an empty list means the registry is
consistent. Each problem names the file it is about.
"""

import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from finresearch.core.provenance import RunManifest
from finresearch.registry.ledger import ChainError, read_chain
from finresearch.registry.models import (
    TRIAL_ID,
    Boundaries,
    DecisionKind,
    HypothesisCard,
    OwnerDecision,
    Refusal,
    Relation,
    Segment,
    Source,
    Status,
    TrialRecord,
    Universe,
    plan_fingerprint,
    reads_real_data,
)
from finresearch.report.standard import ReportError, body_fingerprint, parse

HYPOTHESES = Path("registry/hypotheses")
RELATIONS = Path("registry/relations")
SOURCES = Path("registry/sources")
TRIALS = Path("registry/trials.jsonl")
OWNER_DECISIONS = Path("registry/owner_decisions.jsonl")
REFUSALS = Path("registry/refusals.jsonl")
BOUNDARIES = Path("registry/boundaries.jsonl")
REPORTS = Path("reports")
APPEND_ONLY = (TRIALS, OWNER_DECISIONS, REFUSALS, BOUNDARIES)


@dataclass
class Card:
    card: HypothesisCard
    raw: dict[str, Any]
    path: Path


@dataclass
class Registry:
    hypotheses: dict[str, Card] = field(default_factory=lambda: dict[str, Card]())
    relations: dict[str, Relation] = field(default_factory=lambda: dict[str, Relation]())
    sources: dict[str, Source] = field(default_factory=lambda: dict[str, Source]())
    trials: list[TrialRecord] = field(default_factory=lambda: list[TrialRecord]())
    decisions: list[OwnerDecision] = field(default_factory=lambda: list[OwnerDecision]())
    refusals: list[Refusal] = field(default_factory=lambda: list[Refusal]())
    boundaries: list[Boundaries] = field(default_factory=lambda: list[Boundaries]())


def _errors(where: Path, exc: ValidationError) -> list[str]:
    return [
        f"{where}: {'.'.join(str(p) for p in e['loc']) or '<record>'}: {e['msg']}"
        for e in exc.errors()
    ]


def _load_toml_dir[M: BaseModel](
    root: Path, rel: Path, model: type[M], problems: list[str]
) -> list[tuple[M, dict[str, Any], Path]]:
    out: list[tuple[M, dict[str, Any], Path]] = []
    for path in sorted((root / rel).glob("*.toml")):
        shown = path.relative_to(root)
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
            obj = model.model_validate(raw)
        except tomllib.TOMLDecodeError as exc:
            problems.append(f"{shown}: not valid TOML ({exc})")
            continue
        except ValidationError as exc:
            problems.extend(_errors(shown, exc))
            continue
        if getattr(obj, "id", None) != path.stem:
            problems.append(f"{shown}: file name must be the id ({getattr(obj, 'id', None)}.toml)")
            continue
        out.append((obj, raw, shown))
    return out


def _load_chain[M: BaseModel](
    root: Path, rel: Path, model: type[M], problems: list[str]
) -> list[M]:
    try:
        rows = read_chain(root / rel)
    except ChainError as exc:
        problems.append(str(exc).replace(str(root) + "/", ""))
        return []
    out: list[M] = []
    for n, row in enumerate(rows, start=1):
        try:
            out.append(model.model_validate(row))
        except ValidationError as exc:
            problems.extend(_errors(Path(f"{rel}:{n}"), exc))
    return out


def load(root: Path) -> tuple[Registry, list[str]]:
    problems: list[str] = []
    reg = Registry()
    for card, raw, path in _load_toml_dir(root, HYPOTHESES, HypothesisCard, problems):
        reg.hypotheses[card.id] = Card(card, raw, path)
    reg.relations = {r.id: r for r, _, _ in _load_toml_dir(root, RELATIONS, Relation, problems)}
    reg.sources = {s.id: s for s, _, _ in _load_toml_dir(root, SOURCES, Source, problems)}
    reg.trials = _load_chain(root, TRIALS, TrialRecord, problems)
    reg.decisions = _load_chain(root, OWNER_DECISIONS, OwnerDecision, problems)
    reg.refusals = _load_chain(root, REFUSALS, Refusal, problems)
    reg.boundaries = _load_chain(root, BOUNDARIES, Boundaries, problems)
    return reg, problems


def _check_sequence(
    rel: Path, ids: list[str], times: list[Any], prefix: str, width: int
) -> list[str]:
    problems: list[str] = []
    for n, (rid, expected) in enumerate(zip(ids, range(1, len(ids) + 1), strict=True), start=1):
        if rid != f"{prefix}-{expected:0{width}d}":
            problems.append(f"{rel}:{n}: id {rid} out of sequence")
    problems.extend(
        f"{rel}:{n}: recorded_at goes backwards"
        for n in range(2, len(times) + 1)
        if times[n - 1] < times[n - 2]
    )
    return problems


def _check_cards(reg: Registry) -> list[str]:
    problems: list[str] = []
    for c in reg.hypotheses.values():
        frozen = c.card.registered_plan
        if frozen is not None and str(plan_fingerprint(c.raw["plan"])) != frozen:
            problems.append(f"{c.path}: the plan was changed after registration")
        problems.extend(
            f"{c.path}: unknown data source {s}" for s in c.card.data if s not in reg.sources
        )
        need = c.card.data_level
        if need is None or any(s not in reg.sources for s in c.card.data):
            continue  # nothing to check, or an unknown source, reported above
        levels = [reg.sources[s].data_level for s in c.card.data]
        finest = max((lv.rank for lv in levels if lv is not None), default=0)
        if finest < need.rank:
            problems.append(
                f"{c.path}: the mechanism needs {need} data, the finest listed source is "
                + (f"L{finest}" if finest else "of no data level")
            )
    return problems


def _check_trial(
    t: TrialRecord, n: int, reg: Registry, decisions: dict[str, OwnerDecision]
) -> list[str]:
    where = f"{TRIALS}:{n}"
    c = reg.hypotheses.get(t.hypothesis)
    if c is None:
        return [f"{where}: unknown hypothesis {t.hypothesis}"]
    card, problems = c.card, list[str]()
    if t.universe is None and card.scope.universe is not Universe.SYNTHETIC:
        problems.append(f"{where}: the line does not name its universe ({card.scope.universe})")
    elif t.universe is not None and t.universe != card.scope.universe:
        problems.append(
            f"{where}: universe {t.universe} is not {t.hypothesis}'s ({card.scope.universe})"
        )
    if reads_real_data(card, reg.sources) and not t.sealed:
        problems.append(
            f"{where}: {t.hypothesis} reads real data, so its metrics belong in the private ledger"
        )
    registered = card.registered_at
    clock = RunManifest.from_dict(t.manifest).clock_limit
    bounds = {
        Segment.EXPLORATION: card.plan.exploration,
        Segment.CONFIRMATION: card.plan.confirmation,
        Segment.VAULT: card.plan.vault,
    }
    if t.segment in bounds:
        segment = bounds[t.segment]
        if segment is None:
            problems.append(f"{where}: {t.hypothesis} has no {t.segment} segment")
        elif clock is None or clock.date() > segment.end:
            problems.append(
                f"{where}: clock limit passes the end of the {t.segment} segment ({segment.end})"
            )
    if t.segment in {Segment.CONFIRMATION, Segment.VAULT, Segment.FORWARD} and (
        registered is None or registered > t.recorded_at
    ):
        problems.append(f"{where}: {t.segment} trial before {t.hypothesis} was registered")
    if t.segment is Segment.VAULT:
        d = decisions.get(t.vault_approval or "")
        if d is None or d.kind is not DecisionKind.VAULT_ACCESS or d.subject != t.hypothesis:
            problems.append(
                f"{where}: vault trial without the owner's vault_access decision for {t.hypothesis}"
            )
        elif d.recorded_at > t.recorded_at:
            problems.append(f"{where}: vault trial recorded before the owner's approval")
    return problems


def _check_trials(reg: Registry) -> list[str]:
    decisions = {d.decision_id: d for d in reg.decisions}
    problems: list[str] = []
    for n, t in enumerate(reg.trials, start=1):
        problems.extend(_check_trial(t, n, reg, decisions))
    confirmations = Counter(t.hypothesis for t in reg.trials if t.segment is Segment.CONFIRMATION)
    problems.extend(
        f"{TRIALS}: {h} has {k} confirmation trials; the protocol allows one"
        for h, k in confirmations.items()
        if k > 1
    )
    for c in reg.hypotheses.values():
        if (
            c.card.status in {Status.CONFIRMED, Status.INCONCLUSIVE}
            and confirmations[c.card.id] == 0
        ):
            problems.append(
                f"{c.path}: status {c.card.status} needs a confirmation trial in the ledger"
            )
    for d in reg.decisions:
        if d.kind is DecisionKind.VAULT_ACCESS and d.subject not in reg.hypotheses:
            problems.append(
                f"{OWNER_DECISIONS}: {d.decision_id} grants vault access to unknown {d.subject!r}"
            )
    return problems


def report_problems(rel: str, text: str, t: TrialRecord) -> list[str]:
    """Whether a standard report is ``t``'s, with its body as the ledger fingerprinted it."""
    try:
        header, body = parse(text)
    except ReportError as exc:
        return [f"{rel}: {exc}"]
    problems: list[str] = []
    expected = (
        t.trial_id,
        t.hypothesis,
        str(t.segment),
        t.result_fingerprint,
        t.output_fingerprint,
    )
    found = (
        header.trial_id,
        header.hypothesis,
        header.segment,
        header.result_fingerprint,
        header.output_fingerprint,
    )
    if found != expected:
        problems.append(f"{rel}: header does not match the ledger entry")
    if str(body_fingerprint(body)) != t.output_fingerprint:
        problems.append(f"{rel}: body does not match the output fingerprint (was it edited?)")
    return problems


def _check_reports(root: Path, reg: Registry) -> list[str]:
    """Every public trial has its report here, every report has its trial, and they agree.

    A sealed trial's report is in the private ledger (``registry.private``), never here.
    """
    problems: list[str] = []
    trials = {t.trial_id: t for t in reg.trials}
    files = {p.stem: p for p in sorted((root / REPORTS).glob("*.md")) if TRIAL_ID.fullmatch(p.stem)}
    problems.extend(
        f"{REPORTS}/{tid}.md: no trial {tid} in the ledger" for tid in files if tid not in trials
    )
    for tid, t in trials.items():
        rel = REPORTS / f"{tid}.md"
        if t.sealed:
            if tid in files:
                problems.append(f"{rel}: {tid} is sealed; its report belongs in the private ledger")
            continue
        if tid not in files:
            problems.append(f"{rel}: missing (every trial has a standard report)")
            continue
        problems.extend(report_problems(str(rel), files[tid].read_text(encoding="utf-8"), t))
    return problems


def _check_refusals(reg: Registry) -> list[str]:
    return [
        f"{REFUSALS}:{n}: unknown hypothesis {r.hypothesis}"
        for n, r in enumerate(reg.refusals, start=1)
        if r.hypothesis not in reg.hypotheses
    ]


def _check_boundaries(root: Path, reg: Registry) -> list[str]:
    """One record per universe; every plan for that universe stays inside its segments."""
    problems: list[str] = []
    by_universe: dict[str, Boundaries] = {}
    for n, b in enumerate(reg.boundaries, start=1):
        if b.universe in by_universe:
            problems.append(
                f"{BOUNDARIES}:{n}: {b.universe} already has its segments; they never move"
            )
            continue
        by_universe[b.universe] = b
        if not any((root / "docs" / "decisions").glob(f"{b.decision}-*.md")):
            problems.append(f"{BOUNDARIES}:{n}: decision {b.decision} not found in docs/decisions/")
    for c in reg.hypotheses.values():
        b = by_universe.get(c.card.scope.universe)
        plan = c.card.plan
        if b is None:
            continue
        for name in ("exploration", "confirmation", "vault"):
            r = getattr(plan, name)
            seg = b.segment(name)
            if r is not None and not (seg.start <= r.start and r.end <= seg.end):
                problems.append(
                    f"{c.path}: plan.{name} {r.start}..{r.end} is outside "
                    f"{b.universe}'s {name} segment {seg.start}..{seg.end}"
                )
    return problems


def check(root: Path) -> list[str]:
    reg, problems = load(root)
    problems += _check_sequence(
        TRIALS, [t.trial_id for t in reg.trials], [t.recorded_at for t in reg.trials], "T", 6
    )
    problems += _check_sequence(
        OWNER_DECISIONS,
        [d.decision_id for d in reg.decisions],
        [d.recorded_at for d in reg.decisions],
        "D",
        4,
    )
    problems += _check_sequence(
        REFUSALS,
        [r.refusal_id for r in reg.refusals],
        [r.recorded_at for r in reg.refusals],
        "Q",
        6,
    )
    problems += _check_cards(reg)
    problems += _check_trials(reg)
    problems += _check_refusals(reg)
    problems += _check_reports(root, reg)
    problems += _check_sequence(
        BOUNDARIES,
        [b.boundary_id for b in reg.boundaries],
        [b.recorded_at for b in reg.boundaries],
        "B",
        4,
    )
    problems += _check_boundaries(root, reg)
    return problems
