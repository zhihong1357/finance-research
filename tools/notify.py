"""Telegram one-way notifications (decision 0026, step 2).

Runs in GitHub Actions (``.github/workflows/notify.yml``) on the standard
library alone: it reads the repository through the GitHub REST API and sends
plain-text messages through the Telegram Bot API. It never touches the dataset
and imports nothing from ``finresearch``, so it cannot affect collection.

What it sends:

- **Alerts.** An open issue whose body carries one of the configured markers
  (the monitor's outage issues, the quality check's failure reminders) and has
  no ``sent`` label is announced, then labelled. A closed one with the ``sent``
  label but not the ``recovered`` label is announced as recovered, then
  labelled. Labels go on only after Telegram accepted the message, so a failed
  send is retried by the next run: at least once, never silently lost.
- **The weekly digest.** The first successful run that starts after the weekly
  cut-off (Monday 01:00 UTC) sends it. Whether an earlier run already did is
  read from this workflow's own runs: GitHub's scheduler drops and delays runs,
  so the digest cannot wait for one particular schedule to fire.
- **A test message**, followed by a digest, when the owner starts the workflow
  by hand.

Why labels and ``workflow_run``: issues opened with a job's ``GITHUB_TOKEN``
start no workflows, so an ``issues`` trigger would never fire for the
monitor's issues. The workflow runs after the monitor and the quality alert
instead, and on a fallback schedule; the labels make every run a full sweep
that is safe to repeat.

The bot token and the chat id come from GitHub Secrets and are never logged; a
failed call is reported by status and Telegram's own description only.
"""

import json
import logging
import os
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Protocol, cast

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "notify.toml"
MILESTONES = ROOT / "docs" / "milestones.toml"
GITHUB_API = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
SUCCEEDED = "success"
FAILED = frozenset({"failure", "timed_out", "startup_failure"})
MANUAL_EVENT = "workflow_dispatch"
_DAYS_PER_WEEK = 7
_HOURS_PER_DAY = 24
_ELLIPSIS = "\n……（太长，后面省略了，详情去 GitHub 看）"
TEST_MESSAGE = (
    "✅ 测试消息：Telegram 通知已经接通。\n"
    "以后数据出事会立刻推一条，恢复时再推一条“已恢复”；每周一推一份简报。"
    "下面是现在的简报。"
)

log = logging.getLogger("notify")

type Fetch = Callable[[urllib.request.Request, float], bytes]
type Json = dict[str, Any]


class NotifyError(RuntimeError):
    """A GitHub or Telegram call failed. The message never contains a secret."""


# ---------------------------------------------------------------- settings
@dataclass(frozen=True, slots=True)
class Settings:
    markers: tuple[str, ...]
    sent_label: str
    recovered_label: str
    recovery_lookback: timedelta
    digest_weekday: int
    digest_hour: int
    lookback: timedelta
    previous_runs: timedelta
    milestones_shown: int
    quiet_workflows: frozenset[str]
    dont: str
    telegram_api: str
    max_chars: int
    telegram_timeout: float
    workflow: str
    per_page: int
    github_timeout: float

    def __post_init__(self) -> None:
        if not self.markers or not all(self.markers):
            raise ValueError("at least one non-empty issue marker is needed")
        if self.sent_label == self.recovered_label:
            raise ValueError("the sent and recovered labels must differ")
        if not 0 <= self.digest_weekday < _DAYS_PER_WEEK:
            raise ValueError("digest weekday must be 0 (Monday) to 6 (Sunday)")
        if not 0 <= self.digest_hour < _HOURS_PER_DAY:
            raise ValueError("digest hour must be 0 to 23")
        if self.max_chars <= len(_ELLIPSIS):
            raise ValueError("max_chars is too small")
        if not self.telegram_api.startswith("https://"):
            raise ValueError("the Telegram API must be https")


def load_settings(path: Path = CONFIG) -> Settings:
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    i, d, t, g = cfg["issues"], cfg["digest"], cfg["telegram"], cfg["github"]
    return Settings(
        markers=tuple(str(m) for m in i["markers"]),
        sent_label=str(i["sent_label"]),
        recovered_label=str(i["recovered_label"]),
        recovery_lookback=timedelta(days=int(i["recovery_lookback_days"])),
        digest_weekday=int(d["weekday"]),
        digest_hour=int(d["hour_utc"]),
        lookback=timedelta(days=int(d["lookback_days"])),
        previous_runs=timedelta(days=int(d["previous_runs_days"])),
        milestones_shown=int(d["milestones_shown"]),
        quiet_workflows=frozenset(str(w) for w in d["quiet_workflows"]),
        dont=str(d["dont"]),
        telegram_api=str(t["api"]).rstrip("/"),
        max_chars=int(t["max_chars"]),
        telegram_timeout=float(t["timeout_seconds"]),
        workflow=str(g["workflow"]),
        per_page=int(g["per_page"]),
        github_timeout=float(g["timeout_seconds"]),
    )


@dataclass(frozen=True, slots=True)
class Milestone:
    day: date
    what: str


def load_milestones(path: Path = MILESTONES) -> list[Milestone]:
    with path.open("rb") as f:
        items = tomllib.load(f).get("milestone", [])
    out: list[Milestone] = []
    for m in items:
        day = m["date"]
        if not isinstance(day, date) or isinstance(day, datetime):
            raise ValueError(f"milestone date must be a plain date: {day!r}")
        out.append(Milestone(day, str(m["what"])))
    return out


# ---------------------------------------------------------------- what GitHub holds
@dataclass(frozen=True, slots=True)
class Issue:
    number: int
    title: str
    url: str
    is_open: bool
    labels: frozenset[str]
    body: str


@dataclass(frozen=True, slots=True)
class Run:
    workflow: str
    created: datetime
    conclusion: str | None


@dataclass(frozen=True, slots=True)
class Pull:
    number: int
    title: str
    url: str
    draft: bool


@dataclass(frozen=True, slots=True)
class Tally:
    succeeded: int
    failed: int
    last_failed: bool

    @property
    def light(self) -> str:
        if self.last_failed:
            return "🔴"
        return "🟡" if self.failed else "🟢"


# ---------------------------------------------------------------- deciding what to send
def is_alert(issue: Issue, markers: Sequence[str]) -> bool:
    return any(m in issue.body for m in markers)


def to_announce(issues: Iterable[Issue], s: Settings) -> list[Issue]:
    """Open alert issues not yet pushed."""
    new = (
        i for i in issues if i.is_open and is_alert(i, s.markers) and s.sent_label not in i.labels
    )
    return sorted(new, key=lambda i: i.number)


def to_recover(issues: Iterable[Issue], s: Settings) -> list[Issue]:
    """Closed issues pushed as alerts whose recovery has not been pushed."""
    back = (
        i
        for i in issues
        if not i.is_open and s.sent_label in i.labels and s.recovered_label not in i.labels
    )
    return sorted(back, key=lambda i: i.number)


def digest_cutoff(now: datetime, weekday: int, hour: int) -> datetime:
    """The latest weekly cut-off at or before ``now``."""
    day = now.date() - timedelta(days=(now.weekday() - weekday) % _DAYS_PER_WEEK)
    cut = datetime.combine(day, time(hour), tzinfo=UTC)
    return cut if cut <= now else cut - timedelta(days=_DAYS_PER_WEEK)


def digest_due(cutoff: datetime, earlier_starts: Iterable[datetime]) -> bool:
    """Due unless an earlier successful run started after the cut-off (and so sent it)."""
    return not any(t >= cutoff for t in earlier_starts)


def tally(runs: Iterable[Run], quiet: frozenset[str]) -> dict[str, Tally]:
    """Successes and failures per workflow; cancelled, skipped and unfinished runs do not count."""
    by: dict[str, list[Run]] = {}
    for r in runs:
        if r.workflow in quiet or (r.conclusion != SUCCEEDED and r.conclusion not in FAILED):
            continue
        by.setdefault(r.workflow, []).append(r)
    out: dict[str, Tally] = {}
    for name, rs in sorted(by.items()):
        last = max(rs, key=lambda r: r.created)
        out[name] = Tally(
            sum(r.conclusion == SUCCEEDED for r in rs),
            sum(r.conclusion in FAILED for r in rs),
            last.conclusion in FAILED,
        )
    return out


def upcoming(milestones: Iterable[Milestone], today: date, count: int) -> list[Milestone]:
    return sorted((m for m in milestones if m.day >= today), key=lambda m: m.day)[:count]


def clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - len(_ELLIPSIS)] + _ELLIPSIS


# ---------------------------------------------------------------- the messages
def _items(issues: Iterable[Issue]) -> list[str]:
    return [f"· #{i.number} {i.title}\n  {i.url}" for i in issues]


def alert_message(issues: Sequence[Issue]) -> str:
    return "\n".join(
        [
            f"🔴 出事了：开了 {len(issues)} 个提醒问题",
            *_items(issues),
            "",
            "你不用马上动手：数据恢复后问题会自动关闭，这里会再推一条“已恢复”。"
            "一直不恢复的话，把链接发给 Claude，问它怎么处理。",
        ]
    )


def recovery_message(issues: Sequence[Issue]) -> str:
    return "\n".join([f"🟢 已恢复：{len(issues)} 个提醒问题已关闭", *_items(issues)])


def _sentence(alerts: Sequence[Issue], lights: Mapping[str, Tally], ready: int) -> str:
    if alerts:
        return f"有 {len(alerts)} 个提醒问题还开着，系统在自动处理，见红绿灯。"
    if any(t.last_failed for t in lights.values()):
        return "有工作流最近一次运行失败，见红绿灯。"
    if ready:
        return f"一切正常；有 {ready} 个拉取请求等你合并。"
    return "一切正常：采集和检查都在自动运行，没有要你做的事。"


def digest(
    now: datetime,
    runs: Iterable[Run],
    pulls: Sequence[Pull],
    alerts: Sequence[Issue],
    next_up: Sequence[Milestone],
    s: Settings,
) -> str:
    lights = tally(runs, s.quiet_workflows)
    ready = [p for p in pulls if not p.draft]
    drafts = [p for p in pulls if p.draft]
    start = now - s.lookback
    days = s.lookback.days
    lines = [
        f"📋 每周简报（{start:%m-%d} 至 {now:%m-%d} UTC）",
        "",
        f"一句话：{_sentence(alerts, lights, len(ready))}",
        "",
        f"红绿灯（最近 {days} 天的自动运行）",
    ]
    for name, t in lights.items():
        last = "，最近一次失败" if t.last_failed else ""
        lines.append(f"{t.light} {name}：成功 {t.succeeded}，失败 {t.failed}{last}")
    if not lights:
        lines.append("⚪ 最近没有自动运行的记录")
    lines += [f"🔴 开着的提醒：#{i.number} {i.title}\n  {i.url}" for i in alerts]
    lines += ["", "要你做的事"]
    lines += [f"· 合并：#{p.number} {p.title}\n  {p.url}" for p in ready] or ["没有。"]
    lines += ["", "接下来"]
    lines += [f"· AI 还在做：#{p.number} {p.title}" for p in drafts]
    lines += [f"· {m.day:%m-%d} {m.what}" for m in next_up]
    if not drafts and not next_up:
        lines.append("没有排定的日期。")
    lines += ["", "不要做", s.dont]
    return "\n".join(lines)


# ---------------------------------------------------------------- talking to GitHub and Telegram
def _urlopen(req: urllib.request.Request, timeout: float) -> bytes:
    # every URL is https: GitHub's API from the runner's environment, Telegram's from config
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _issue(raw: Json) -> Issue:
    return Issue(
        number=int(raw["number"]),
        title=str(raw["title"]),
        url=str(raw["html_url"]),
        is_open=raw["state"] == "open",
        labels=frozenset(str(label["name"]) for label in raw.get("labels", [])),
        body=str(raw.get("body") or ""),
    )


class GitHub:
    """The few REST calls the notifier needs, with the job's ``GITHUB_TOKEN``."""

    def __init__(
        self, api: str, repo: str, token: str, s: Settings, fetch: Fetch = _urlopen
    ) -> None:
        if not api.startswith("https://"):
            raise ValueError("the GitHub API must be https")
        self._base = f"{api.rstrip('/')}/repos/{repo}"
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
            "User-Agent": "finresearch-notify",
        }
        self._s = s
        self._fetch = fetch

    def _call(
        self,
        method: str,
        path: str,
        params: Mapping[str, object] | None = None,
        payload: object = None,
    ) -> object:
        url = self._base + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, headers=self._headers, method=method)  # noqa: S310
        try:
            body = self._fetch(req, self._s.github_timeout)
        except urllib.error.HTTPError as e:
            e.close()
            raise NotifyError(f"GitHub {method} {path}: HTTP {e.code}") from None
        except urllib.error.URLError as e:
            raise NotifyError(f"GitHub {method} {path}: {e.reason}") from None
        return json.loads(body) if body else None

    def _pages(self, path: str, params: Mapping[str, object], key: str | None = None) -> list[Json]:
        items: list[Json] = []
        page = 1
        while True:
            got = self._call("GET", path, {**params, "per_page": self._s.per_page, "page": page})
            batch = cast(Json, got).get(key) if key and isinstance(got, dict) else got
            if not isinstance(batch, list):
                raise NotifyError(f"GitHub GET {path}: unexpected reply")
            batch = cast(list[Json], batch)
            items.extend(batch)
            if len(batch) < self._s.per_page:
                return items
            page += 1

    def open_issues(self) -> list[Issue]:
        raw = self._pages("/issues", {"state": "open"})
        return [_issue(r) for r in raw if "pull_request" not in r]

    def closed_sent(self, since: datetime) -> list[Issue]:
        params = {"state": "closed", "labels": self._s.sent_label, "since": _iso(since)}
        return [_issue(r) for r in self._pages("/issues", params) if "pull_request" not in r]

    def add_label(self, number: int, label: str) -> None:
        self._call("POST", f"/issues/{number}/labels", payload={"labels": [label]})

    def runs_since(self, since: datetime) -> list[Run]:
        """Runs created since then, under their workflow's name.

        A run's own ``name`` is its title, which ``run-name`` can change (the
        collection workflow titles each run by its group), so runs are grouped by
        their workflow file and named after the workflow.
        """
        names = {
            str(w["path"]): str(w["name"])
            for w in self._pages("/actions/workflows", {}, "workflows")
        }
        raw = self._pages("/actions/runs", {"created": f">={_iso(since)}"}, "workflow_runs")
        return [
            Run(
                names.get(str(r["path"]), str(r["path"])),
                _utc(r["created_at"]),
                r.get("conclusion"),
            )
            for r in raw
        ]

    def own_starts(self, since: datetime, current_run: int) -> list[datetime]:
        """When this workflow's earlier successful runs started."""
        path = f"/actions/workflows/{self._s.workflow}/runs"
        params = {"status": SUCCEEDED, "created": f">={_iso(since)}"}
        raw = self._pages(path, params, "workflow_runs")
        return [_utc(r["run_started_at"]) for r in raw if int(r["id"]) != current_run]

    def open_pulls(self) -> list[Pull]:
        raw = self._pages("/pulls", {"state": "open"})
        return [
            Pull(int(r["number"]), str(r["title"]), str(r["html_url"]), bool(r["draft"]))
            for r in raw
        ]


def _description(body: bytes) -> str:
    try:
        return str(json.loads(body).get("description", "no description"))
    except ValueError, AttributeError:
        return "unreadable reply"


class Telegram:
    """Sends plain text to one chat. The token sits in the URL path, so URLs are never logged."""

    def __init__(
        self, api: str, token: str, chat_id: str, timeout: float, fetch: Fetch = _urlopen
    ) -> None:
        self._url = f"{api}/bot{token}/sendMessage"
        self._chat = chat_id
        self._timeout = timeout
        self._fetch = fetch

    def send(self, text: str) -> None:
        payload = {
            "chat_id": self._chat,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        }
        req = urllib.request.Request(  # noqa: S310
            self._url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            body = self._fetch(req, self._timeout)
        except urllib.error.HTTPError as e:
            with e:
                detail = _description(e.read())
            raise NotifyError(f"Telegram: HTTP {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise NotifyError(f"Telegram: {e.reason}") from None
        try:
            ok = bool(json.loads(body).get("ok"))
        except ValueError, AttributeError:
            ok = False
        if not ok:
            raise NotifyError(f"Telegram: {_description(body)}")


# ---------------------------------------------------------------- one run
class Repository(Protocol):
    def open_issues(self) -> list[Issue]: ...
    def closed_sent(self, since: datetime) -> list[Issue]: ...
    def add_label(self, number: int, label: str) -> None: ...
    def runs_since(self, since: datetime) -> list[Run]: ...
    def own_starts(self, since: datetime, current_run: int) -> list[datetime]: ...
    def open_pulls(self) -> list[Pull]: ...


class Sender(Protocol):
    def send(self, text: str) -> None: ...


def run(
    gh: Repository,
    tg: Sender,
    s: Settings,
    milestones: Sequence[Milestone],
    now: datetime,
    *,
    test: bool,
    current_run: int,
) -> list[str]:
    """One full sweep; returns what was sent. Raises ``NotifyError`` on the first failed call."""
    done: list[str] = []
    issues = gh.open_issues()
    new = to_announce(issues, s)
    if new:
        tg.send(clip(alert_message(new), s.max_chars))
        for i in new:
            gh.add_label(i.number, s.sent_label)
        done.append(f"推送了 {len(new)} 个新的提醒问题")
    back = to_recover(gh.closed_sent(now - s.recovery_lookback), s)
    if back:
        tg.send(clip(recovery_message(back), s.max_chars))
        for i in back:
            gh.add_label(i.number, s.recovered_label)
        done.append(f"推送了 {len(back)} 个已恢复的问题")
    if test:
        tg.send(TEST_MESSAGE)
        done.append("推送了测试消息")
        due = True
    else:
        cutoff = digest_cutoff(now, s.digest_weekday, s.digest_hour)
        due = digest_due(cutoff, gh.own_starts(cutoff - s.previous_runs, current_run))
    if due:
        alerts = [i for i in issues if is_alert(i, s.markers)]
        text = digest(
            now,
            gh.runs_since(now - s.lookback),
            gh.open_pulls(),
            alerts,
            upcoming(milestones, now.date(), s.milestones_shown),
            s,
        )
        tg.send(clip(text, s.max_chars))
        done.append("推送了周报")
    return done


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    env = os.environ if env is None else env
    args = sys.argv[1:] if argv is None else argv
    token, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        log.info("没有配置 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，跳过。")
        log.info("设置方法见 docs/owner-guide.md 的“手机通知”。")
        return 0
    repo, gh_token = env.get("GITHUB_REPOSITORY", ""), env.get("GITHUB_TOKEN", "")
    if not repo or not gh_token:
        log.error("需要 GITHUB_REPOSITORY 和 GITHUB_TOKEN（GitHub Actions 会提供）。")
        return 1
    s = load_settings()
    gh = GitHub(env.get("GITHUB_API_URL", GITHUB_API), repo, gh_token, s)
    tg = Telegram(s.telegram_api, token, chat, s.telegram_timeout)
    test = bool(args) and args[0] == MANUAL_EVENT
    try:
        done = run(
            gh,
            tg,
            s,
            load_milestones(),
            datetime.now(UTC),
            test=test,
            current_run=int(env.get("GITHUB_RUN_ID", "0")),
        )
    except NotifyError as e:
        log.error("%s", e)
        return 1
    for line in done or ["没有要推送的。"]:
        log.info("%s", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
