"""The Philadelphia Fed's Real-Time Data Set for Macroeconomists (Phase 2.6.4).

For each macro variable the data set has one workbook in which every column is
a *vintage*: the variable's whole history as the public could see it at that
time (docs/architecture.md 7.3). Rows are observation periods (``1947:Q1``,
``1947:01``); a cell is ``#N/A`` where the vintage has no value yet. Column
headers name the vintage: ``ROUTPUT65M11`` is the November 1965 monthly
vintage, ``RUC65Q4`` the fourth-quarter 1965 vintage.

What a vintage date means, from the data set's documentation: a monthly vintage
is the data available "around the middle" of its month; a quarterly vintage the
data available in the middle month of its quarter (February, May, August or
November). No day is given. So a vintage's ``available_at`` is the first day of
the month after (after the middle month, for a quarterly vintage): never early,
at most about two weeks late. The latest vintages can be newer than that bound
when we fetch them (the data set is updated as the agencies publish), so
``available_at`` is the earlier of the bound and the fetch time: we saw the
values then, so they were public then.

Several vintages can be clipped to the same fetch: on 2026-11-30 the data set
already had the December 2026 vintage, so November's (bound December 1) and
December's were both public at the fetch. They are one version, the one the
public saw at that instant: for each period, the value of the newest of them
that has one (a period missing from the newest sees the one before, as a
missing value does between versions).

Across fetches, a vintage that came out before its bound is public from the
first fetch that showed it, not from each later one. The 2026-12-07 fetch alone
dates November's vintage at its bound (December 1) and December's at the fetch;
merged with the 11-30 fetch, that put November's values back from December 1 to
7, after December's had been public. ``parse_history`` reads every stored
workbook, oldest fetch first, and keeps from each only the versions that show
something new: a vintage seen for the first time, or with values that changed.
Those versions are dated as one fetch dates them, so no value is dated earlier
than a single fetch would date it. A vintage corrected after its bound joins the
newer vintages already public then, so the newest still wins.

Two-digit vintage years take the century that puts them no later than the
year after the fetch: a vintage can come out before its month (December 2026's
was out by November 30), so January's can be fetched in December. ``64`` is
1964, ``26`` is 2026 and ``27`` is 2027 when fetched in 2026.

Levels are as published. Index levels (prices, hours) change base period from
one vintage to another, so compare growth rates within one vintage, not levels
across vintages.

The links to the workbooks carry a hash that changes, so ``fetch`` reads each
variable's page and takes the link to the configured file from it.

Terms: research use is allowed; the files stay in the private dataset
(docs/architecture.md 7.5).
"""

import hashlib
import html
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from finresearch.core.time import ensure_utc, month_start
from finresearch.data import fixed, sheets, vintages
from finresearch.data.fixed import FixedPointError
from finresearch.data.sheets import SheetError
from finresearch.data.table import PitTable
from finresearch.data.vintages import Frequency, VintageError
from finresearch.sources import http
from finresearch.sources.base import Adapter, Response, SourceError

SOURCE = "philly.rtdsm"
TABLE = "macro.rtdsm"
SITE = "https://www.philadelphiafed.org"
PAGE = f"{SITE}/surveys-and-data/real-time-data-research"
MISSING = "#N/A"
_HEADER = re.compile(r"^(?P<series>[A-Z]+?)(?P<yy>\d{2})(?P<kind>[MQ])(?P<n>\d{1,2})$")
_PERIOD_Q = re.compile(r"^(?P<y>\d{4}):Q(?P<q>[1-4])$")
_PERIOD_M = re.compile(r"^(?P<y>\d{4}):(?P<m>\d{2})$")
_MONTHS_PER_QUARTER = 3
_CENTURY = 100
_YEARS_AHEAD = 1  # a vintage fetched before its month can belong to the next year
_MONTHS = 12


def fetch(config: Mapping[str, Any], now: datetime) -> list[Response]:
    """Each configured workbook, found through its variable's page."""
    now = ensure_utc(now)
    out: list[Response] = []
    for page, file in dict(config["files"]).items():
        listing = http.request("GET", f"{PAGE}/{page}").decode("utf-8", errors="replace")
        links = re.findall(rf'href="(/-/media/[^"]*/{re.escape(str(file))}[^"]*)"', listing)
        if len(set(links)) != 1:
            raise SourceError(f"{SOURCE}: {len(set(links))} links to {file} on the {page} page")
        url = SITE + html.unescape(links[0])
        out.append(Response(str(file).removesuffix(".xlsx"), url, now, http.request("GET", url)))
    return out


def vintage_year(yy: int, fetched_at: datetime) -> int:
    year = fetched_at.year // _CENTURY * _CENTURY + yy
    return year - _CENTURY if year > fetched_at.year + _YEARS_AHEAD else year


def bound_of(header: str, fetched_at: datetime) -> tuple[str, datetime]:
    """The series of a vintage column such as ``ROUTPUT65M11`` and its vintage's bound.

    The bound is the first instant of the month after the vintage's month, not
    clipped to the fetch: it orders vintages from oldest to newest.
    """
    m = _HEADER.match(header)
    if m is None:
        raise SourceError(f"{SOURCE}: {header!r} is not a vintage column")
    year, n = vintage_year(int(m["yy"]), fetched_at), int(m["n"])
    month = n if m["kind"] == "M" else n * _MONTHS_PER_QUARTER - 1  # the quarter's middle month
    if not 1 <= month <= _MONTHS:
        raise SourceError(f"{SOURCE}: {header!r} names no month")
    after = month_start(date(year, month, 1), 1)
    return m["series"], datetime(after.year, after.month, after.day, tzinfo=UTC)


def known_by(header: str, fetched_at: datetime) -> tuple[str, datetime]:
    """The series and the ``available_at`` of a vintage column such as ``ROUTPUT65M11``."""
    series, bound = bound_of(header, fetched_at)
    return series, min(bound, fetched_at)


def period(label: object) -> tuple[date, Frequency]:
    text = str(label).strip()
    if m := _PERIOD_Q.match(text):
        return date(int(m["y"]), (int(m["q"]) - 1) * _MONTHS_PER_QUARTER + 1, 1), Frequency.QUARTER
    if m := _PERIOD_M.match(text):
        return date(int(m["y"]), int(m["m"]), 1), Frequency.MONTH
    raise SourceError(f"{SOURCE}: {text!r} is not an observation period")


def parse(content: bytes, fetched_at: datetime) -> PitTable:
    """One workbook -> every value of every vintage, repeats within it dropped."""
    return parse_rows(_cells(content), fetched_at)


def parse_rows(cells: list[list[sheets.Cell]], fetched_at: datetime) -> PitTable:
    """The cells of a workbook's sheet (``DATE`` column, then one column per vintage)."""
    fetched_at = ensure_utc(fetched_at)
    periods, columns = _columns(cells, fetched_at)
    return vintages.compact(_table(periods, _groups(columns, fetched_at), fetched_at))


def parse_history(items: Iterable[tuple[bytes, datetime, str]]) -> Iterator[PitTable]:
    """Every stored workbook (content, fetch time, URL), oldest fetch first -> one table each.

    Each table holds the versions of its workbook that show something new: a
    vintage seen for the first time or with changed values, grouped as
    ``parse`` groups it. A vintage shown again unchanged is not dated again.
    The tables keep repeats: a value equal to an older vintage's can stand
    alone once that one is corrected, so compact only after merging.
    """
    # vintage (series, bound) -> digest of its values, and when those were first public
    public: dict[tuple[str, datetime], tuple[bytes, datetime]] = {}
    last: datetime | None = None
    for content, fetched_at, _ in items:
        fetched_at = ensure_utc(fetched_at)
        if last is not None and fetched_at < last:
            raise SourceError(f"{SOURCE}: the workbooks are not in the order they were fetched")
        last = fetched_at
        periods, columns = _columns(_cells(content), fetched_at)
        new: set[datetime] = set()
        for c in columns:
            vintage, digest, known = (c.series, c.bound), c.digest(), min(c.bound, fetched_at)
            if vintage not in public or public[vintage][0] != digest:
                public[vintage] = (digest, known)
                new.add(known)
        groups = _groups(columns, fetched_at)
        for known in new:
            newest = max(c.bound for c in groups[known])
            # Newer vintages already public then still win over a correction dated at its bound.
            groups[known] += [
                c for c in columns if c.bound > newest and public[(c.series, c.bound)][1] <= known
            ]
        yield _table(periods, {k: g for k, g in groups.items() if k in new}, fetched_at)


def _cells(content: bytes) -> list[list[sheets.Cell]]:
    try:
        return sheets.rows(content)
    except SheetError as exc:
        raise SourceError(f"{SOURCE}: {exc}") from exc


def _columns(
    cells: list[list[sheets.Cell]], fetched_at: datetime
) -> tuple[list[tuple[date, Frequency]], list[_Column]]:
    """The sheet's periods and its vintage columns that have values, checked."""
    if not cells or not cells[0] or str(cells[0][0]).strip().upper() != "DATE":
        raise SourceError(f"{SOURCE}: the first column is not DATE")
    headers = [str(h).strip() for h in cells[0][1:]]
    periods = [period(r[0]) for r in cells[1:]]
    if len({f for _, f in periods}) > 1:
        raise SourceError(f"{SOURCE}: monthly and quarterly periods in one sheet")
    columns = [_column(cells, periods, col, h, fetched_at) for col, h in enumerate(headers, 1)]
    columns = [c for c in columns if c.texts]
    if len({c.series for c in columns}) > 1:
        raise SourceError(f"{SOURCE}: more than one variable in one workbook")
    return periods, columns


def _groups(columns: list[_Column], fetched_at: datetime) -> dict[datetime, list[_Column]]:
    """The columns by when they were public: the earlier of the bound and the fetch."""
    by_known: dict[datetime, list[_Column]] = {}
    for c in columns:
        by_known.setdefault(min(c.bound, fetched_at), []).append(c)
    return by_known


def _table(
    periods: list[tuple[date, Frequency]],
    by_known: dict[datetime, list[_Column]],
    fetched_at: datetime,
) -> PitTable:
    """One version per group, public at its instant: each period from the newest vintage."""
    tables: list[PitTable] = []
    for known, group in by_known.items():
        newest = max(group, key=lambda c: c.bound)
        texts: dict[date, str] = {}
        for c in sorted(group, key=lambda c: c.bound):  # newer vintages overwrite older ones
            texts.update(c.texts)
        try:
            values = fixed.parse(list(texts.values()), floats=True, trim=True)
            tables.append(
                vintages.versions(
                    TABLE,
                    newest.series,
                    periods[0][1],
                    list(texts),
                    values,
                    [known] * len(texts),
                    fetched_at,
                )
            )
        except (FixedPointError, VintageError) as exc:
            raise SourceError(f"{SOURCE}: {newest.header}: {exc}") from exc
    return vintages.concat(TABLE, tables)


@dataclass(frozen=True)
class _Column:
    header: str
    series: str
    bound: datetime
    texts: dict[date, str]  # period start -> the value as decimal text, in sheet order

    def digest(self) -> bytes:
        """A short stand-in for the column's values, to tell when they change."""
        text = "\n".join(f"{start.isoformat()} {v}" for start, v in sorted(self.texts.items()))
        return hashlib.sha256(text.encode()).digest()


def _column(
    cells: list[list[sheets.Cell]],
    periods: list[tuple[date, Frequency]],
    col: int,
    header: str,
    fetched_at: datetime,
) -> _Column:
    series, bound = bound_of(header, fetched_at)
    texts: dict[date, str] = {}
    for (start, _), row in zip(periods, cells[1:], strict=True):
        cell = row[col] if col < len(row) else None
        if cell is None or cell == "" or cell == MISSING:
            continue
        if not isinstance(cell, float | int) or isinstance(cell, bool):
            raise SourceError(f"{SOURCE}: {header} {start}: {cell!r} is not a number")
        if start in texts:
            raise SourceError(f"{SOURCE}: {header}: the period from {start} is listed twice")
        texts[start] = sheets.number_text(cell)
    return _Column(header, series, bound, texts)


ADAPTER = Adapter(SOURCE, fetch, parse, parse_history=parse_history)
