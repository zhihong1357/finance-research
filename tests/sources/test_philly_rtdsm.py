import random
from datetime import date, datetime, timedelta
from decimal import Decimal

import httpx2
import pytest

from finresearch.core.time import utc
from finresearch.data import vintages
from finresearch.data.table import PitTable, versions_as_of
from finresearch.sources.base import SourceError
from finresearch.sources.philly_rtdsm import (
    ADAPTER,
    PAGE,
    SITE,
    bound_of,
    known_by,
    parse,
    parse_history,
    parse_rows,
)
from tests.data.test_sheets import workbook
from tests.sources.conftest import FakeServer

FETCHED = utc(2026, 11, 15, 6, 41)
# Made-up real output, in the data set's layout: periods down, vintages across.
GRID: list[list[object]] = [
    ["DATE", "ROUTPUT26M8", "ROUTPUT26M9", "ROUTPUT26M11"],
    ["2026:Q1", 100.0, 100.0, 100.5],
    ["2026:Q2", "#N/A", 101.2, 101.2],
    ["2026:Q3", "#N/A", "#N/A", 102.0],
]


@pytest.mark.parametrize(
    ("header", "series", "known"),
    [
        ("ROUTPUT65M11", "ROUTPUT", utc(1965, 12, 1)),
        ("EMPLOY64M12", "EMPLOY", utc(1965, 1, 1)),  # 64 is 1964 when fetched in 2026
        ("RUC65Q4", "RUC", utc(1965, 12, 1)),  # the fourth quarter's middle month is November
        ("RUC26Q1", "RUC", utc(2026, 3, 1)),
        ("P26M11", "P", FETCHED),  # not over yet when fetched: public by the fetch
        ("P27M1", "P", FETCHED),  # January 2027's, out early: 2027, not 1927
        ("P65M1", "P", utc(1965, 2, 1)),  # 2065 is more than a year after the fetch
    ],
)
def test_a_vintage_is_known_by_the_end_of_its_month(
    header: str, series: str, known: object
) -> None:
    assert known_by(header, FETCHED) == (series, known)


def test_each_query_sees_the_vintage_public_then() -> None:
    t = parse(workbook(GRID), FETCHED)
    assert t.name == "macro.rtdsm"

    def at(when: object) -> dict[date, Decimal]:
        rows = versions_as_of(t, when).to_pylist()  # type: ignore[arg-type]
        return {r["event_time"].date(): Decimal(r["value"]).scaleb(-r["value_scale"]) for r in rows}

    assert at(utc(2026, 9, 1)) == {date(2026, 1, 1): Decimal("100.0")}
    assert at(utc(2026, 10, 1)) == {
        date(2026, 1, 1): Decimal("100.0"),
        date(2026, 4, 1): Decimal("101.2"),
    }
    assert at(FETCHED) == {
        date(2026, 1, 1): Decimal("100.5"),
        date(2026, 4, 1): Decimal("101.2"),
        date(2026, 7, 1): Decimal("102.0"),
    }
    # Repeats inside the workbook are dropped: Q2's 101.2 appears once, from September.
    assert vintages.revisions(t, "ROUTPUT", date(2026, 4, 1)) == [
        (utc(2026, 10, 1), Decimal("101.2"))
    ]
    # Q1 twice (100.0, then 100.5 in November), Q2 and Q3 once each.
    assert t.num_rows == 4


# 2026-11-30: the December vintage was already out, so November's (bound December 1)
# and December's were both public at the fetch.
EARLY = utc(2026, 11, 30, 6, 41)
EARLY_GRID: list[list[object]] = [
    ["DATE", "ROUTPUT26M10", "ROUTPUT26M11", "ROUTPUT26M12"],
    ["2026:Q1", 100.0, 100.5, 100.7],
    ["2026:Q2", 101.0, 101.2, "#N/A"],  # missing from December: November's value stands
    ["2026:Q3", "#N/A", 102.0, 102.4],
]


def test_vintages_clipped_to_the_same_fetch_are_one_version_the_newest_wins() -> None:
    assert bound_of("ROUTPUT26M11", EARLY) == ("ROUTPUT", utc(2026, 12, 1))
    assert bound_of("ROUTPUT26M12", EARLY) == ("ROUTPUT", utc(2027, 1, 1))
    t = parse(workbook(EARLY_GRID), EARLY)  # before the fix: "two rows share keys"

    def at(when: object) -> dict[date, Decimal]:
        rows = versions_as_of(t, when).to_pylist()  # type: ignore[arg-type]
        return {r["event_time"].date(): Decimal(r["value"]).scaleb(-r["value_scale"]) for r in rows}

    # October's vintage, public from November 1.
    assert at(utc(2026, 11, 1)) == {
        date(2026, 1, 1): Decimal("100.0"),
        date(2026, 4, 1): Decimal("101.0"),
    }
    # At the fetch: December's values, and November's where December has none.
    assert at(EARLY) == {
        date(2026, 1, 1): Decimal("100.7"),
        date(2026, 4, 1): Decimal("101.2"),
        date(2026, 7, 1): Decimal("102.4"),
    }
    # November's 100.5 for Q1 was never the newest value at any fetch: no row.
    assert vintages.revisions(t, "ROUTPUT", date(2026, 1, 1)) == [
        (utc(2026, 11, 1), Decimal("100.0")),
        (EARLY, Decimal("100.7")),
    ]
    # Q1 twice, Q2 twice (101.0, then November's 101.2), Q3 once.
    assert t.num_rows == 5


def test_the_newest_vintage_wins_wherever_its_column_is() -> None:
    reordered = [[row[0], row[3], row[1], row[2]] for row in EARLY_GRID]
    assert (
        parse(workbook(reordered), EARLY).fingerprint
        == parse(workbook(EARLY_GRID), EARLY).fingerprint
    )


def test_monthly_observations() -> None:
    t = parse_rows([["DATE", "PCPI26M10"], ["2026:09", 330.123]], FETCHED)
    assert t.table.column("frequency").to_pylist() == ["M"]
    assert vintages.revisions(t, "PCPI", date(2026, 9, 1)) == [
        (utc(2026, 11, 1), Decimal("330.123"))
    ]


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ([["YEAR", "X26M8"], ["2026:Q1", 1.0]], "not DATE"),
        ([["DATE", "X26M8"], ["2026-Q1", 1.0]], "not an observation period"),
        ([["DATE", "X26M8"], ["2026:Q1", "high"]], "not a number"),
        ([["DATE", "hello"], ["2026:Q1", 1.0]], "not a vintage column"),
        ([["DATE", "X26M13"], ["2026:Q1", 1.0]], "names no month"),
        ([["DATE", "X26M8", "Y26M8"], ["2026:Q1", 1.0, 2.0]], "more than one variable"),
        ([["DATE", "X26M8"], ["2026:Q1", 1.0], ["2026:01", 1.0]], "monthly and quarterly"),
        ([["DATE", "X26M8"], ["2026:Q1", 1.0], ["2026:Q1", 2.0]], "listed twice"),
        # A vintage dated before the period ended would be a look into the future.
        ([["DATE", "X26M2"], ["2026:Q1", 1.0]], "before it ends"),
    ],
)
def test_unexpected_content_is_refused(grid: list[list[object]], message: str) -> None:
    with pytest.raises(SourceError, match=message):
        parse(workbook(grid), FETCHED)


def test_fetch_finds_each_workbook_through_its_page(server: FakeServer) -> None:
    link = "/-/media/FRBP/x/data-files/xlsx/routputMvQd.xlsx?sc_lang=en&amp;hash=AB12"

    def handler(r: httpx2.Request) -> httpx2.Response:
        if str(r.url) == f"{PAGE}/routput":
            return httpx2.Response(
                200, content=f'<a href="{link}">x</a><a href="{link}">y</a>'.encode()
            )
        return httpx2.Response(200, content=b"workbook")

    server.handler = handler
    (response,) = ADAPTER.fetch({"files": {"routput": "routputMvQd.xlsx"}}, FETCHED)
    assert response.name == "routputMvQd"
    assert (
        response.url
        == SITE + "/-/media/FRBP/x/data-files/xlsx/routputMvQd.xlsx?sc_lang=en&hash=AB12"
    )
    assert response.content == b"workbook"
    server.handler = lambda _r: httpx2.Response(200, content=b"<p>no links</p>")
    with pytest.raises(SourceError, match="0 links"):
        ADAPTER.fetch({"files": {"routput": "routputMvQd.xlsx"}}, FETCHED)


def test_a_correction_to_an_old_vintage_wins_when_merged_latest() -> None:
    before = parse(workbook(GRID), FETCHED)
    fixed_grid = [row[:] for row in GRID]
    fixed_grid[1][1] = 99.9  # the curator corrects the August vintage's Q1 value
    after = parse(workbook(fixed_grid), utc(2026, 11, 22, 6, 41))
    with pytest.raises(vintages.VintageError, match="disagree"):
        vintages.merge("macro.rtdsm", [before, after])
    t = vintages.merge("macro.rtdsm", [before, after], vintages.Conflicts.LATEST)
    assert vintages.revisions(t, "ROUTPUT", date(2026, 1, 1))[0] == (
        utc(2026, 9, 1),
        Decimal("99.9"),
    )


def test_january_out_in_december_is_the_next_year() -> None:
    # The data set has put out the next month's vintage before the month began; in
    # December that vintage's year is the next one. Read as 1927, its values would
    # be public before their periods ended, and the workbook was refused.
    december = utc(2026, 12, 28, 6, 41)
    grid = [["DATE", "ROUTPUT26M12", "ROUTPUT27M1"], ["2026:Q3", 102.4, 102.5]]
    assert bound_of("ROUTPUT27M1", december) == ("ROUTPUT", utc(2027, 2, 1))
    t = parse(workbook(grid), december)
    assert vintages.revisions(t, "ROUTPUT", date(2026, 7, 1)) == [(december, Decimal("102.5"))]


MID = utc(2026, 11, 16, 6, 41)
LATER = utc(2026, 12, 7, 6, 41)
# EARLY_GRID as fetched before December's vintage was out.
NOVEMBER_GRID = [row[:3] for row in EARLY_GRID]


def _changed(grid: list[list[object]], col: int, values: list[object]) -> list[list[object]]:
    out = [row[:] for row in grid]
    for row, v in zip(out[1:], values, strict=True):
        row[col] = v
    return out


def _history(*fetches: tuple[datetime, list[list[object]]]) -> PitTable:
    tables = list(parse_history((workbook(g), when, "u") for when, g in fetches))
    return vintages.compact(vintages.merge("macro.rtdsm", tables, vintages.Conflicts.LATEST))


def _one_by_one(*fetches: tuple[datetime, list[list[object]]]) -> PitTable:
    tables = [parse(workbook(g), when) for when, g in fetches]
    return vintages.compact(vintages.merge("macro.rtdsm", tables, vintages.Conflicts.LATEST))


def _q(t: PitTable, quarter: int) -> list[tuple[datetime, Decimal]]:
    return vintages.revisions(t, "ROUTPUT", date(2026, quarter * 3 - 2, 1))


def test_a_vintage_out_early_is_public_from_the_first_fetch_that_showed_it() -> None:
    fetches = [(MID, NOVEMBER_GRID), (EARLY, EARLY_GRID), (LATER, EARLY_GRID)]
    t = _history(*fetches)
    assert _q(t, 1) == [
        (utc(2026, 11, 1), Decimal("100.0")),
        (MID, Decimal("100.5")),
        (EARLY, Decimal("100.7")),
    ]
    assert _q(t, 2) == [(utc(2026, 11, 1), Decimal("101.0")), (MID, Decimal("101.2"))]
    assert _q(t, 3) == [(MID, Decimal("102.0")), (EARLY, Decimal("102.4"))]
    # Each fetch on its own dates November's vintage at its bound in the December
    # fetch: its values came back from December 1 until that fetch.
    assert _q(_one_by_one(*fetches), 1) == [
        (utc(2026, 11, 1), Decimal("100.0")),
        (MID, Decimal("100.5")),
        (EARLY, Decimal("100.7")),
        (utc(2026, 12, 1), Decimal("100.5")),
        (LATER, Decimal("100.7")),
    ]


def test_a_vintage_changed_before_its_bound_is_new_from_the_fetch_that_showed_the_change() -> None:
    revised = _changed(EARLY_GRID, 3, [100.8, "#N/A", 102.4])  # December's Q1 changes
    t = _history((MID, NOVEMBER_GRID), (EARLY, EARLY_GRID), (LATER, revised))
    assert _q(t, 1)[-2:] == [(EARLY, Decimal("100.7")), (LATER, Decimal("100.8"))]
    # Back to what it was: new again from that fetch, not from its first sighting.
    back = utc(2026, 12, 14, 6, 41)
    t = _history((MID, NOVEMBER_GRID), (EARLY, EARLY_GRID), (LATER, revised), (back, EARLY_GRID))
    assert _q(t, 1)[-3:] == [
        (EARLY, Decimal("100.7")),
        (LATER, Decimal("100.8")),
        (back, Decimal("100.7")),
    ]


def test_a_correction_after_the_bound_stays_behind_a_newer_vintage() -> None:
    # November's vintage corrected in a December fetch: dated at its bound, December 1,
    # as one fetch dates it, while December's vintage has been public since 11-30.
    corrected = _changed(EARLY_GRID, 2, [100.6, 101.3, 102.0])
    t = _history((MID, NOVEMBER_GRID), (EARLY, EARLY_GRID), (LATER, corrected))
    # Q1: December's 100.7 still wins; the corrected 100.6 never shows.
    assert _q(t, 1) == [
        (utc(2026, 11, 1), Decimal("100.0")),
        (MID, Decimal("100.5")),
        (EARLY, Decimal("100.7")),
    ]
    # Q2: December has no value, so November's corrected 101.3 from its bound.
    assert _q(t, 2) == [
        (utc(2026, 11, 1), Decimal("101.0")),
        (MID, Decimal("101.2")),
        (utc(2026, 12, 1), Decimal("101.3")),
    ]


@pytest.mark.parametrize(("grid", "when"), [(GRID, FETCHED), (EARLY_GRID, EARLY)])
def test_the_history_of_one_workbook_is_its_parse(grid: list[list[object]], when: datetime) -> None:
    (only,) = parse_history([(workbook(grid), when, "u")])
    assert vintages.compact(only).fingerprint == parse(workbook(grid), when).fingerprint


def test_without_a_vintage_out_before_the_one_before_it_the_two_ways_agree() -> None:
    # August's Q1 corrected after its bound. September's equal 100.0 was a repeat in
    # the first fetch; once August's is 99.9 it is a revision of its own.
    corrected = _changed(GRID, 1, [99.9, "#N/A", "#N/A"])
    fetches = [(FETCHED, GRID), (utc(2026, 11, 22, 6, 41), corrected)]
    t, u = _history(*fetches), _one_by_one(*fetches)
    assert _q(t, 1) == [
        (utc(2026, 9, 1), Decimal("99.9")),
        (utc(2026, 10, 1), Decimal("100.0")),
        (FETCHED, Decimal("100.5")),
    ]
    public = ["series", "frequency", "event_time", "available_at", "value", "value_scale"]
    assert t.table.select(public).equals(u.table.select(public))
    # Only when we first had September's 100.0 differs: the first fetch showed it,
    # but fetch by fetch it was dropped there as a repeat of August's.
    first = (
        t.table.column("ingested_at").to_pylist()[1],
        u.table.column("ingested_at").to_pylist()[1],
    )
    assert first == (FETCHED, utc(2026, 11, 22, 6, 41))


def test_the_history_must_be_in_fetch_order() -> None:
    with pytest.raises(SourceError, match="not in the order"):
        list(parse_history([(workbook(GRID), MID, "u"), (workbook(GRID), FETCHED, "u")]))


def _public_view(t: PitTable, when: datetime) -> dict[date, Decimal]:
    rows = versions_as_of(t, when).to_pylist()
    return {r["event_time"].date(): Decimal(r["value"]).scaleb(-r["value_scale"]) for r in rows}


def _random_history(
    rng: random.Random,
) -> tuple[list[tuple[datetime, list[list[object]]]], dict[datetime, dict[date, Decimal]]]:
    """Fetches of a made-up workbook, and what the public saw at each instant that matters.

    Vintages 2026-01 to 2026-12 of four 2025 quarters; each comes out on its bound or
    up to 40 days before (December 2026's was out by November 30), never before the
    one before it, and never changes. About one fetch a week. A vintage is public from
    the earlier of its bound and the first fetch that showed it; the public sees, for
    each quarter, the newest public vintage that has a value.
    """
    quarters = [date(2025, q * 3 - 2, 1) for q in range(1, 5)]
    bounds = [utc(2026 + month // 12, month % 12 + 1, 1) for month in range(1, 13)]
    vintage_values: list[dict[date, Decimal]] = []
    out_at: list[datetime] = []
    for bound in bounds:
        early = bound - timedelta(days=rng.choice([0, 10, 33, 40]))
        out_at.append(max([early, *out_at[-1:]]))
        vintage_values.append(
            {q: Decimal(rng.randrange(1000, 1100)) / 10 for q in quarters if rng.random() < 0.8}
        )
    fetch_times = sorted(
        utc(2026, 1, 20) + timedelta(hours=rng.randrange(0, 360 * 24)) for _ in range(50)
    )
    fetches: list[tuple[datetime, list[list[object]]]] = []
    public: list[datetime | None] = [None] * 12
    for when in fetch_times:
        shown = [m for m in range(12) if out_at[m] <= when]
        if not shown:
            continue
        grid: list[list[object]] = [["DATE", *(f"ROUTPUT26M{m + 1}" for m in shown)]]
        for i, q in enumerate(quarters):
            cells: list[object] = [f"2025:Q{i + 1}"]
            cells += [float(vintage_values[m].get(q, 0)) or "#N/A" for m in shown]
            grid.append(cells)
        fetches.append((when, grid))
        for m in shown:
            public[m] = public[m] or min(bounds[m], when)
    # Every instant a view can change at: when each vintage was public, each bound
    # (one fetch dates a vintage it shows after its bound there), each fetch.
    instants = sorted({t for t in public if t is not None} | set(bounds) | {w for w, _ in fetches})
    seen: dict[datetime, dict[date, Decimal]] = {}
    for t in instants:
        view: dict[date, Decimal] = {}
        for m in range(12):  # oldest to newest: the newest with a value wins
            p = public[m]
            if p is not None and p <= t:
                view.update(vintage_values[m])
        seen[t] = view
    return fetches, seen


def test_merged_history_matches_what_the_public_saw() -> None:
    stale = 0
    for seed in range(10):
        fetches, seen = _random_history(random.Random(seed))
        t, u = _history(*fetches), _one_by_one(*fetches)
        for when, view in seen.items():
            assert _public_view(t, when) == view, (seed, when)
            stale += _public_view(u, when) != view
    assert stale  # fetch by fetch, an older vintage comes back somewhere
