"""Command line.

``finresearch registry check | check-append-only | check-commits | plan-fingerprint``
``finresearch run``        run a study for a hypothesis; ``--record`` enters it in the ledger
    (a run that may read real data always records itself, sealed, and shows no metrics)
``finresearch reproduce``  rerun recorded trials from a blank state and compare fingerprints
``finresearch ledger check | restore | show``  the private half of the trial ledger
    (decision 0028 item 19): compare it with the public half, append public lines a
    stopped run left behind, or show one trial's metrics (never inside GitHub Actions)
``finresearch storage selftest``  write to the remote store, read back, compare, time it
``finresearch collect plan | run``  scheduled collection, one job per source
``finresearch monitor``  data freshness, outage issues, keeping schedules alive
``finresearch archive plan | run``  archive manifests: list, keep what changed, spot-check
``finresearch u1 plan | build | stored | verify | summary``
    U1's tables: which months to build, build one, which are stored, rebuild one
    without pushing and compare, how much is stored
``finresearch backup run | drill``  offsite backup (decision 0014): upload finished days,
    or download a few packs and compare them with the remote store
``finresearch revised build | verify``  tables of revised series (decision 0013): build
    one from every collected response, or rebuild the latest build and compare
``finresearch recorded plan | build | verify``  canonical layer of recorded data (2.10)
``finresearch quality plan | run``  quality checks of U1 (2.7): report every month privately
``finresearch profile run --exchange binance``  data profile of U1 (2.8), exploration only
``finresearch schedules catchup``  start the scheduled runs GitHub missed
``finresearch accept plan | run``  acceptance check of Phase 2.6 (2.6.8) on the real
    data: three times on every row; revisions seen when they happened, not before
"""

import argparse
import json
import os
import sys
import tempfile
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

from finresearch import (
    acceptance,
    archive,
    backup,
    collect,
    monitor,
    profile,
    quality,
    recorded,
    revised,
    schedules,
    u1,
)
from finresearch.core.config import CONFIG_DIR, load_toml
from finresearch.core.time import format_utc, parse_utc
from finresearch.data import bars
from finresearch.data.gdrive import Drive, DriveError
from finresearch.data.gdrive import Settings as DriveSettings
from finresearch.data.hub import HubRemote
from finresearch.data.partitioned import PartitionError
from finresearch.data.pit import AccessRefusedError
from finresearch.data.raw import RawStoreError
from finresearch.data.selftest import selftest
from finresearch.data.store import Limits, StoreError
from finresearch.data.table import TableError
from finresearch.github import GitHub, GitHubError
from finresearch.registry.appendonly import check_append_only, check_commits
from finresearch.registry.ledger import read_chain
from finresearch.registry.models import Boundaries, Refusal, Segment, Universe, plan_fingerprint
from finresearch.registry.private import PrivateLedger, PrivateLedgerError, restore
from finresearch.registry.private import check as check_private
from finresearch.registry.validate import BOUNDARIES, REFUSALS, TRIALS, check, load
from finresearch.runner import RunError, execute, record, reproduce
from finresearch.sources.base import SourceError

EXIT_REFUSED = 2


def _report(problems: list[str], ok: str) -> int:
    for p in problems:
        print(f"problem: {p}")
    print(ok if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="finresearch")
    sub = ap.add_subparsers(dest="area", required=True)

    reg = sub.add_parser("registry", help="registry checks").add_subparsers(
        dest="cmd", required=True
    )
    c = reg.add_parser(
        "check", help="validate every registry file and the cross-file protocol rules"
    )
    c.add_argument("--root", type=Path, default=Path())
    a = reg.add_parser(
        "check-append-only", help="compare append-only history with an earlier commit"
    )
    a.add_argument("--base", required=True, help="the earlier commit, e.g. the pull request base")
    a.add_argument("--root", type=Path, default=Path())
    k = reg.add_parser("check-commits", help="every commit in the ledger is in this history")
    k.add_argument("--root", type=Path, default=Path())
    f = reg.add_parser("plan-fingerprint", help="the fingerprint to record when registering a card")
    f.add_argument("card", type=Path)

    r = sub.add_parser("run", help="run a study for a hypothesis on one data segment")
    r.add_argument("--study", required=True)
    r.add_argument("--hypothesis", required=True)
    r.add_argument("--segment", required=True, choices=[s.value for s in Segment])
    r.add_argument("--record", action="store_true", help="enter the run in the trial ledger")
    r.add_argument("--json-out", type=Path, help="write the run summary as JSON")
    r.add_argument("--root", type=Path, default=Path(), help="repository root")
    r.add_argument("--work", type=Path, help="data directory (default: a fresh temporary one)")
    r.add_argument("--now", type=parse_utc, help="the present for clocks (default: now)")
    r.add_argument(
        "--reproduce",
        metavar="TRIAL",
        help="rerun this sealed trial at its own commit, without recording it (used by reproduce)",
    )

    p = sub.add_parser("reproduce", help="rerun recorded trials and compare fingerprints")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--trial", help="one trial, e.g. T-000001")
    which.add_argument("--synthetic", action="store_true", help="every trial on synthetic data")
    p.add_argument("--root", type=Path, default=Path())

    le = sub.add_parser("ledger", help="the private half of the trial ledger").add_subparsers(
        dest="cmd", required=True
    )
    lc = le.add_parser("check", help="compare the private records with the public ledger")
    lc.add_argument("--root", type=Path, default=Path())
    lr = le.add_parser("restore", help="append public lines that only the private ledger has")
    lr.add_argument("--root", type=Path, default=Path())
    ls = le.add_parser("show", help="print one trial's metrics; refused inside GitHub Actions")
    ls.add_argument("trial", help="a trial id, e.g. T-000002")

    st = sub.add_parser("storage", help="the remote store").add_subparsers(
        dest="cmd", required=True
    )
    t = st.add_parser("selftest", help="write, read back and compare; needs HF_TOKEN, HF_DATASET")
    t.add_argument("--run-id", help="folder name for this check (default: the current time)")

    co = sub.add_parser("collect", help="scheduled collection").add_subparsers(
        dest="cmd", required=True
    )
    cp = co.add_parser("plan", help="print the enabled sources of a group as JSON")
    cp.add_argument("--cron", default="", help="the cron string of a scheduled run")
    cp.add_argument("--group", default="", help="a group name (manual runs)")
    cr = co.add_parser("run", help="fetch one source, keep the raw bytes, push them")
    cr.add_argument("--source", required=True)
    sub.add_parser("monitor", help="check freshness, sync outage issues, keep schedules alive")

    ar = sub.add_parser("archive", help="archive manifests").add_subparsers(
        dest="cmd", required=True
    )
    ar.add_parser("plan", help="print the enabled datasets as JSON")
    arr = ar.add_parser("run", help="list a dataset, push the increment, spot-check files")
    arr.add_argument("--dataset", required=True)
    arr.add_argument("--seed", type=int, help="seed of the spot-check sample (default: today)")

    uu = sub.add_parser("u1", help="U1's tables").add_subparsers(dest="cmd", required=True)
    up = uu.add_parser("plan", help="print the months to build as JSON")
    up.add_argument("--table", help="one table of config/u1.toml (default: all)")
    up.add_argument("--exchange", help="one exchange (default: all)")
    ub = uu.add_parser("build", help="build one month of one table from one exchange; push it")
    ub.add_argument("--table", required=True)
    ub.add_argument("--exchange", required=True)
    ub.add_argument("--month", required=True, help="YYYY-MM")
    ur = uu.add_parser("stored", help="print the months already in the store as JSON")
    ur.add_argument("--table", help="one table of config/u1.toml (default: all)")
    ur.add_argument("--exchange", help="one exchange (default: all)")
    us = uu.add_parser("summary", help="months, rows, input files and size of each table")
    us.add_argument("--table", help="one table of config/u1.toml (default: all)")
    us.add_argument("--exchange", help="one exchange (default: all)")
    uv = uu.add_parser("verify", help="rebuild one stored month without pushing; compare")
    uv.add_argument("--table", required=True)
    uv.add_argument("--exchange", required=True)
    uv.add_argument("--month", required=True, help="YYYY-MM")
    uc = uu.add_parser("crosscheck", help="rebuild sampled days from trades; compare with klines")
    uc.add_argument("--seed", type=int, help="seed of the sample (default: today)")

    rv = sub.add_parser("revised", help="tables of revised series").add_subparsers(
        dest="cmd", required=True
    )
    rv.add_parser("plan", help="print the tables of config/revised.toml as JSON")
    rb = rv.add_parser("build", help="build one table from every response; push it if changed")
    rb.add_argument("--table", required=True)
    rc = rv.add_parser("verify", help="rebuild the latest build without pushing; compare")
    rc.add_argument("--table", required=True)

    bk = sub.add_parser("backup", help="offsite backup").add_subparsers(dest="cmd", required=True)
    bk.add_parser("run", help="upload every finished day not backed up yet")
    bd = bk.add_parser("drill", help="download a few packs at random; compare with the store")
    bd.add_argument("--seed", type=int, help="seed of the sample (default: today)")

    rc = sub.add_parser("recorded", help="canonical layer of recorded data").add_subparsers(
        dest="cmd", required=True
    )
    rc.add_parser("plan", help="print the recorded tables as JSON")
    rb = rc.add_parser("build", help="write every settled month not stored yet")
    rb.add_argument("--table", required=True)
    rv = rc.add_parser("verify", help="build stored months again from their cards and compare")
    rv.add_argument("--table", required=True)
    rv.add_argument("--month", help="only this month (YYYY-MM; default: every stored month)")

    qa = sub.add_parser("quality", help="quality checks of U1").add_subparsers(
        dest="cmd", required=True
    )
    qa.add_parser("plan", help="print the tables checked as JSON")
    qr = qa.add_parser("run", help="check every stored month of one table; report privately")
    qr.add_argument("--table", required=True)
    qr.add_argument("--month", help="only this month (YYYY-MM)")

    pf = sub.add_parser("profile", help="data profile of U1").add_subparsers(
        dest="cmd", required=True
    )
    pr = pf.add_parser("run", help="profile one exchange's bars on the exploration segment")
    pr.add_argument("--exchange", required=True)

    sc = sub.add_parser("schedules", help="scheduled runs").add_subparsers(
        dest="cmd", required=True
    )
    sc.add_parser("catchup", help="start every scheduled run GitHub did not start")

    ac = sub.add_parser("accept", help="acceptance check of Phase 2.6").add_subparsers(
        dest="cmd", required=True
    )
    ac.add_parser("plan", help="print what the check covers as JSON")
    ar = ac.add_parser("run", help="check one revised table or recorded source")
    ar.add_argument("--target", required=True)
    ar.add_argument("--seed", type=int, help="seed of the sample of revisions (default: today)")
    return ap


def _collect(args: argparse.Namespace) -> int:
    cfg = collect.collect_config()
    if args.cmd == "plan":
        group = collect.group_for_cron(cfg, args.cron) if args.cron else args.group
        print(json.dumps(collect.plan(cfg, group)))
        return 0
    hub = load_toml("storage")["hub"]
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-collect-") as tmp:
            result = collect.run_source(
                args.source,
                cfg,
                HubRemote.from_environment(hub),
                Limits.from_config(hub),
                Path(tmp),
                datetime.now(UTC),
            )
    except (SourceError, StoreError) as exc:
        print(f"failed: {exc}")
        return 1
    added = sum(len(r.added) for r in result.pushed)
    print(f"{result.source}: {result.responses} response(s), {added} file(s) pushed")
    return 0


def _warn(text: str) -> None:
    """A warning; inside GitHub Actions also an annotation on the run page."""
    on_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    print(f"::warning::{text}" if on_actions else f"warning: {text}")


def _archive(args: argparse.Namespace) -> int:
    cfg = archive.archive_config()
    if args.cmd == "plan":
        print(json.dumps(archive.plan(cfg)))
        return 0
    now = datetime.now(UTC)
    seed: int = args.seed if args.seed is not None else int(f"{now:%Y%m%d}")
    hub = load_toml("storage")["hub"]
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-archive-") as tmp:
            result = archive.run(
                args.dataset,
                cfg,
                HubRemote.from_environment(hub),
                Limits.from_config(hub),
                Path(tmp),
                now,
                seed,
            )
    except (SourceError, StoreError) as exc:
        print(f"failed: {exc}")
        return 1
    gb = result.bytes_listed / 1e9
    print(f"{result.dataset}: {result.symbols} symbol folders, {result.files} files, {gb:.2f} GB")
    print(
        f"increment {result.increment}: {result.counts}; pushed {len(result.pushed.added)} file(s)"
    )
    if result.described:
        print(f"asked the server about {result.described} file(s) the listing did not describe")
    if result.undescribed and int(cfg["listing"]["describe_max"]) > 0:
        _warn(
            f"{result.dataset}: {result.undescribed} file(s) not described yet; the next run asks"
        )
    if result.describe_error:
        _warn(f"{result.dataset}: asking stopped early: {result.describe_error}")
    if result.no_checksum:
        _warn(f"{result.dataset}: {result.no_checksum} file(s) without an official checksum file")
    if result.skipped:
        _warn(
            f"{result.dataset}: {len(result.skipped)} name(s) are not data files, e.g. "
            f"{result.skipped[0]}"
        )
        for name in result.skipped:
            print(f"  skipped: {name}")
    for change, urls in result.examples.items():
        _warn(f"{result.dataset}: {result.counts[change]} file(s) {change}, e.g. {urls[0]}")
        for url in urls:
            print(f"  {change}: {url}")
    print(f"spot check (seed {seed}): {sum(c.ok for c in result.checks)}/{len(result.checks)} ok")
    for c in result.checks:
        verdict = "ok" if c.ok else "PROBLEM: " + "; ".join(c.problems)
        print(f"  {c.url} {c.size} B sha256={c.sha256[:16]} etag={c.etag}: {verdict}")
    return 0 if result.ok else 1


def _u1(args: argparse.Namespace) -> int:
    cfg = u1.u1_config()
    storage = load_toml("storage")
    hub = storage["hub"]
    try:
        remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
        with tempfile.TemporaryDirectory(prefix="finresearch-u1-") as tmp:
            if args.cmd == "crosscheck":
                now = datetime.now(UTC)
                seed: int = args.seed if args.seed is not None else int(f"{now:%Y%m%d}")
                cc = u1.crosscheck(cfg, remote, limits, Path(tmp), now, seed)
                # Only the verdict here: the numbers are a quality report (decision 0008).
                verdict = "yes" if cc.passed else "NO"
                print(f"cross-check (seed {seed}): {cc.days} contract-days, {cc.minutes} minutes")
                print(f"klines agree with trades within the threshold: {verdict}")
                print(f"report in the private dataset: {cc.report}")
                return 0 if cc.passed else 1
            if args.cmd == "stored":
                tables = [args.table] if args.table else None
                print(
                    json.dumps(
                        [
                            {"table": j.table, "exchange": j.exchange, "month": f"{m:%Y-%m}"}
                            for j in u1.jobs(cfg, tables, args.exchange)
                            for m in u1.stored_months(j, remote)
                        ]
                    )
                )
                return 0
            if args.cmd == "summary":
                # Counts and sizes only (decision 0008): nothing derived from the data's values.
                tables = [args.table] if args.table else None
                for j in u1.jobs(cfg, tables, args.exchange):
                    sm = u1.summary(j, remote)
                    span = f"{sm.months[0]:%Y-%m} to {sm.months[-1]:%Y-%m}" if sm.months else "none"
                    print(
                        f"{sm.table} {sm.exchange}: {len(sm.months)} months ({span}), "
                        f"{sm.rows:,} rows from {sm.inputs:,} files, {sm.bytes / 1e9:.2f} GB"
                    )
                return 0
            if args.cmd == "verify":
                year, month = (int(x) for x in args.month.split("-"))
                check = u1.rebuild_check(
                    u1.job(cfg, args.table, args.exchange),
                    date(year, month, 1),
                    remote,
                    limits,
                    Path(tmp),
                    int(storage["canonical"]["row_group_rows"]),
                )
                name = check.stored.name
                print(f"{name}: rebuilt {check.rebuilt.fingerprint}")
                print(f"{name}: stored  {check.stored.fingerprint}")
                if check.verdict is not u1.Verdict.SAME:
                    _warn(f"{name}: {check.verdict}: {check.detail or 'content differs'}")
                print(f"{name}: {check.verdict}")
                return 0 if check.verdict is u1.Verdict.SAME else 1
            if args.cmd == "plan":
                todo: list[dict[str, str]] = []
                tables = [args.table] if args.table else None
                for j in u1.jobs(cfg, tables, args.exchange):
                    plan = u1.plan(j, remote, limits, Path(tmp) / j.table / j.exchange)
                    for line in plan.stale:
                        _warn(f"{j.label} {line}")
                    todo += [
                        {"table": j.table, "exchange": j.exchange, "month": f"{m:%Y-%m}"}
                        for m in plan.months
                    ]
                print(json.dumps(todo))
                return 0
            year, month = (int(x) for x in args.month.split("-"))
            result = u1.build(
                u1.job(cfg, args.table, args.exchange),
                date(year, month, 1),
                remote,
                limits,
                Path(tmp),
                int(storage["canonical"]["row_group_rows"]),
            )
    except (SourceError, StoreError) as exc:
        print(f"failed: {exc}")
        return 1
    card = result.card
    print(f"{card.name}: {card.rows} rows from {len(card.inputs)} files; {card.fingerprint}")
    if result.from_daily:
        print(f"built from daily files: {', '.join(result.from_daily)}")
    if card.notes:
        # The notes come from the data itself (decision 0008): only their number goes in this
        # public log; the notes are on the partition card in the private dataset.
        _warn(f"{card.name}: {len(card.notes)} note(s) on the partition card")
    print(f"pushed {len(result.pushed.added)} file(s)")
    return 0


def _monitor() -> int:
    try:
        lines = monitor.run(
            collect.collect_config(),
            archive.archive_config(),
            HubRemote.from_environment(load_toml("storage")["hub"]),
            GitHub.from_environment(),
            datetime.now(UTC),
            backup.backup_config(),
        )
    except (StoreError, GitHubError) as exc:
        print(f"error: {exc}")
        return 1
    for line in lines:
        print(line)
    return 0


def _selftest(args: argparse.Namespace) -> int:
    cfg = load_toml("storage")
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        remote = HubRemote.from_environment(cfg["hub"])
        with tempfile.TemporaryDirectory(prefix="finresearch-selftest-") as tmp:
            report = selftest(
                remote, Path(tmp), cfg["selftest"], Limits.from_config(cfg["hub"]), run_id
            )
    except StoreError as exc:
        print(f"error: {exc}")
        return 1
    print(report.to_json())
    return 0 if report.ok else 1


def _private_ledger() -> PrivateLedger:
    cfg = load_toml("storage")
    hub = cfg["hub"]
    remote = HubRemote.from_environment(hub)
    return PrivateLedger(remote, Limits.from_config(hub), str(cfg["ledger"]["prefix"]))


def _run(args: argparse.Namespace) -> int:
    recorded_at = datetime.now(UTC)
    now: datetime = args.now or recorded_at
    with tempfile.TemporaryDirectory(prefix="finresearch-run-") as tmp:
        work: Path = args.work or Path(tmp)
        try:
            out = execute(
                args.root,
                args.study,
                args.hypothesis,
                Segment(args.segment),
                work=work,
                now=now,
                recorded_at=recorded_at,
                private=_private_ledger,
                reproducing=args.reproduce,
            )
        except AccessRefusedError as exc:
            last = Refusal.model_validate(read_chain(args.root / REFUSALS)[-1])
            print(f"refused: {exc}")
            print(f"recorded as {last.refusal_id} in {REFUSALS}")
            return EXIT_REFUSED
    if args.json_out:
        args.json_out.write_text(json.dumps(out.summary(), sort_keys=True, indent=2) + "\n")
    if out.sealed:
        # Logs of a public repository are public: a run on real data shows fingerprints only.
        _print_fingerprints(out.manifest.fingerprint, out.output_fingerprint)
        print(f"metrics fingerprint: {out.metrics_fingerprint}")
        if out.trial is None:
            print(f"reran {args.reproduce}; nothing recorded")
            return 0
        print(f"recorded {out.trial.trial_id} at {format_utc(out.trial.recorded_at)}, sealed")
        print(f"private record: {out.private_path}; public line: {TRIALS} (commit it)")
        return 0
    for name, value in out.metrics.items():
        print(f"{name}: {value:.6g}")
    _print_fingerprints(out.manifest.fingerprint, out.output_fingerprint)
    if not out.manifest.reproducible:
        print("note: uncommitted changes, so this run cannot be recorded")
    if args.record:
        trial, path = record(args.root, out, recorded_at)
        print(f"recorded {trial.trial_id} at {format_utc(trial.recorded_at)}; report: {path}")
    return 0


def _print_fingerprints(result: object, output: object) -> None:
    print(f"result fingerprint: {result}")
    print(f"output fingerprint: {output}")


def _ledger(args: argparse.Namespace) -> int:
    """Logs carry trial ids and verdicts only, except ``show``, which never runs in Actions."""
    if args.cmd == "show" and os.environ.get("GITHUB_ACTIONS"):
        print("error: `ledger show` prints results, and logs of a public repository are public")
        return 1
    try:
        ledger = _private_ledger()
        if args.cmd == "show":
            entry = ledger.fetch(args.trial)
            for name, value in entry.metrics.items():
                print(f"{name}: {value:.6g}")
            print(entry.report)
            return 0
        if args.cmd == "restore":
            added = restore(args.root, ledger)
            print(f"appended {', '.join(added)} to {TRIALS}" if added else "nothing to restore")
            return 0
        reg, problems = load(args.root)
        if problems:
            return _report(problems, "")
        return _report(check_private(reg.trials, ledger), "private ledger: ok")
    except (StoreError, PrivateLedgerError) as exc:
        print(f"error: {exc}")
        return 1


def _reproduce(args: argparse.Namespace) -> int:
    reg, problems = load(args.root)
    if problems:
        return _report(problems, "")
    trials = [
        t
        for t in reg.trials
        if t.trial_id == args.trial
        or (
            args.synthetic
            and reg.hypotheses[t.hypothesis].card.scope.universe is Universe.SYNTHETIC
        )
    ]
    if args.trial and not trials:
        return _report([f"no trial {args.trial} in the ledger"], "")
    found: list[str] = []
    for t in trials:
        print(f"reproducing {t.trial_id} at {t.manifest['code']['commit'][:12]} ...")
        found.extend(reproduce(args.root, t))
    return _report(found, f"reproduced {len(trials)} trial(s): fingerprints match")


def _backup(args: argparse.Namespace) -> int:
    """Logs carry counts only (decision 0008)."""
    cfg = backup.backup_config()
    if not cfg.get("enabled", False):
        print("backup: disabled in config/backup.toml")
        return 0
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    drive = Drive.from_environment(DriveSettings.from_config(cfg["drive"]))
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-backup-") as tmp:
            if args.cmd == "run":
                r = backup.run(cfg, remote, drive, limits, Path(tmp), datetime.now(UTC))
                print(f"backup: {r.uploaded} uploaded, {r.already} already there, {r.pending} left")
                return 0
            now = datetime.now(UTC)
            seed: int = args.seed if args.seed is not None else int(f"{now:%Y%m%d}")
            d = backup.drill(cfg, remote, drive, limits, seed)
    except StoreError as exc:
        print(f"failed: {exc}")
        return 1
    finally:
        drive.close()
    print(f"drill (seed {seed}): {d.packs} pack(s), {d.files} file(s), {len(d.mismatched)} differ")
    return 1 if d.mismatched else 0


def _revised(args: argparse.Namespace) -> int:
    """Logs carry counts and verdicts only: the tables are third-party data (decision 0008)."""
    if args.cmd == "plan":
        print(json.dumps(sorted(revised.specs())))
        return 0
    s = revised.spec(args.table)
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-revised-") as tmp:
            if args.cmd == "build":
                made = revised.build(s, remote, limits, Path(tmp), datetime.now(UTC))
                if made.responses == 0:
                    print(f"{s.table}: no response collected yet; nothing to build")
                elif made.card is None:
                    print(f"{s.table}: {made.responses} response(s), unchanged; nothing pushed")
                else:
                    print(
                        f"{s.table}: {made.responses} response(s), build {made.card.built}, "
                        f"{made.rows} rows, {made.pushed} file(s) pushed"
                    )
                return 0
            check = revised.verify(s, remote, limits, Path(tmp))
    except StoreError as exc:
        print(f"failed: {exc}")
        return 1
    print(f"{check.table} build {check.built}: {check.verdict} ({check.detail})")
    return 0 if check.verdict is revised.Verdict.SAME else 1


def _recorded(args: argparse.Namespace) -> int:
    cfg = load_toml("recorded")
    if args.cmd == "plan":
        print(json.dumps(sorted(recorded.specs(cfg))))
        return 0
    s = recorded.spec(args.table, cfg)
    rows = int(cfg["row_group_rows"])
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-recorded-") as tmp:
            if args.cmd == "build":
                b = recorded.build(s, remote, limits, Path(tmp), datetime.now(UTC), rows)
                print(
                    f"{s.table}: {b.responses} response(s); "
                    f"wrote {len(b.months_written)} month(s), {b.pushed} file(s)"
                )
                if b.months_waiting:
                    print(f"{s.table}: not settled yet: {', '.join(b.months_waiting)}")
                return 0
            months = (
                [date.fromisoformat(f"{args.month}-01")]
                if args.month
                else sorted(recorded.stored_months(s, remote))
            )
            changed = 0
            for i, m in enumerate(months):
                result = recorded.verify(
                    s, m, remote, limits, Path(tmp) / str(i), rows, Path(tmp) / "raw"
                )
                changed += result != "same"
                print(f"{s.table} {m:%Y-%m}: {result}", flush=True)
            print(f"{s.table}: {len(months) - changed} of {len(months)} month(s) same")
            return 0 if changed == 0 else 1
    except (StoreError, PartitionError, RawStoreError) as exc:
        print(f"failed: {exc}")
        return 1


def _quality(args: argparse.Namespace) -> int:
    """Logs carry counts only: the reports name contracts and times (decision 0008)."""
    if args.cmd == "plan":
        print(json.dumps(sorted(quality.CHECKERS)))
        return 0
    only = date.fromisoformat(f"{args.month}-01") if args.month else None
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-quality-") as tmp:
            r = quality.run(
                args.table,
                remote,
                limits,
                Path(tmp),
                datetime.now(UTC),
                load_toml("quality"),
                u1.u1_config(),
                only,
                lambda line: print(line, flush=True),
            )
    except (StoreError, PartitionError) as exc:
        print(f"failed: {exc}")
        return 1
    print(f"{r.table}: {r.fresh.line()}")
    print(f"{r.table}: {r.months} month(s), {r.findings} check(s)")
    for name, months in sorted(r.flagged.items()):
        print(f"{r.table}: flagged in {months} month(s): {name}")
    return 0


def _profile(args: argparse.Namespace) -> int:
    """The results are derived from third-party data: they go to the private dataset only."""
    cfg = load_toml("profile")
    if args.exchange not in cfg["exchanges"]:
        print(f"error: {args.exchange} is not one of {cfg['exchanges']}")
        return 1
    chain = read_chain(CONFIG_DIR.parent / BOUNDARIES)
    found = [Boundaries.model_validate(r) for r in chain if r.get("universe") == Universe.U1.value]
    if not found:
        print("error: U1 has no segments in registry/boundaries.jsonl")
        return 1
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    fmt = int(u1.u1_config()["tables"][bars.NAME]["format"])
    read = profile.door_reader(found[0], remote, limits, fmt, args.exchange)
    try:
        p = profile.profile(found[0], args.exchange, read, cfg)
        with tempfile.TemporaryDirectory(prefix="finresearch-profile-") as tmp:
            path = profile.save(p, remote, limits, Path(tmp), datetime.now(UTC).date())
    except (StoreError, PartitionError) as exc:
        print(f"failed: {exc}")
        return 1
    print(f"U1 {args.exchange}: {len(p.months)} month(s), {len(p.breadth)} quarter window(s)")
    print(f"written to the private dataset: {path}")
    return 0


def _schedules() -> int:
    cfg = load_toml("schedules")
    groups = {str(g["cron"]): name for name, g in collect.collect_config()["groups"].items()}
    try:
        lines = schedules.catch_up(
            cfg,
            CONFIG_DIR.parent,
            GitHub.from_environment(),
            datetime.now(UTC),
            groups,
            str(cfg["ref"]),
        )
    except GitHubError as exc:
        print(f"error: {exc}")
        return 1
    for line in lines:
        print(line)
    return 0


def _accept(args: argparse.Namespace) -> int:
    """Logs carry counts only: the data are third-party (decision 0008)."""
    if args.cmd == "plan":
        print(json.dumps(acceptance.targets()))
        return 0
    seed: int = args.seed if args.seed is not None else int(f"{datetime.now(UTC):%Y%m%d}")
    hub = load_toml("storage")["hub"]
    remote, limits = HubRemote.from_environment(hub), Limits.from_config(hub)
    try:
        with tempfile.TemporaryDirectory(prefix="finresearch-accept-") as tmp:
            r = acceptance.run(args.target, remote, limits, Path(tmp), seed)
    except StoreError as exc:
        print(f"failed: {exc}")
        return 1
    except TableError as exc:  # a row without its three times, or fetched before public
        print(f"{args.target}: FAIL ({exc})")
        return 1
    print(f"{r.target}: {r.times.rows} rows with three times; {r.times.early} public too early")
    if r.probe is not None:
        p = r.probe
        print(
            f"{r.target} (seed {seed}): {p.revised} revised observations; "
            f"{p.probed} revisions asked before and at, {p.wrong} wrong answers"
        )
    print(f"{r.target}: {'pass' if r.ok else 'FAIL'}")
    return 0 if r.ok else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    try:
        if args.area == "run":
            return _run(args)
        if args.area == "reproduce":
            return _reproduce(args)
        if args.area == "ledger":
            return _ledger(args)
        if args.area == "storage":
            return _selftest(args)
        if args.area == "collect":
            return _collect(args)
        if args.area == "monitor":
            return _monitor()
        if args.area == "archive":
            return _archive(args)
        if args.area == "u1":
            return _u1(args)
        if args.area == "revised":
            return _revised(args)
        if args.area == "backup":
            return _backup(args)
        if args.area == "accept":
            return _accept(args)
        if args.area == "schedules":
            return _schedules()
        if args.area == "quality":
            return _quality(args)
        if args.area == "recorded":
            return _recorded(args)
        if args.area == "profile":
            return _profile(args)
    except (
        RunError,
        collect.CollectError,
        archive.ArchiveError,
        u1.U1Error,
        revised.RevisedError,
        backup.BackupError,
        acceptance.AcceptanceError,
        quality.QualityError,
        recorded.RecordedError,
        profile.ProfileError,
        DriveError,
    ) as exc:
        print(f"error: {exc}")
        return 1
    if args.cmd == "check":
        return _report(check(args.root), "registry: ok")
    if args.cmd == "check-append-only":
        return _report(check_append_only(args.root, args.base), "append-only history: ok")
    if args.cmd == "check-commits":
        return _report(check_commits(args.root), "recorded commits: ok")
    raw = tomllib.loads(Path(args.card).read_text(encoding="utf-8"))
    print(plan_fingerprint(raw["plan"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
