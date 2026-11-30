import io
import json
import logging
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from tools.notify import (
    TEST_MESSAGE,
    GitHub,
    Issue,
    Milestone,
    NotifyError,
    Pull,
    Run,
    Tally,
    Telegram,
    clip,
    digest,
    digest_cutoff,
    digest_due,
    load_milestones,
    load_settings,
    main,
    run,
    tally,
    to_announce,
    to_recover,
    upcoming,
)

S = load_settings()
OUTAGE = "<!-- finresearch:outage key=source:deribit.book_summary -->\n数据源已经 10 小时没有新数据"
QUALITY = "质量检查工作流没有成功完成。\n<!-- finresearch:quality-run:1:7:1 -->"
SENT, BACK = S.sent_label, S.recovered_label


def utc(*a: int) -> datetime:
    return datetime(*a, tzinfo=UTC)


def issue(number: int, body: str, *, is_open: bool = True, labels: tuple[str, ...] = ()) -> Issue:
    return Issue(
        number,
        f"问题 {number}",
        f"https://x/issues/{number}",
        is_open,
        frozenset(labels),
        body,
    )


# ---------------------------------------------------------------- settings and milestones
def test_the_repository_settings_load() -> None:
    assert (S.digest_weekday, S.digest_hour) == (0, 1)  # Monday 01:00 UTC
    assert S.max_chars < 4096  # Telegram's limit for one message
    assert "通知" in S.quiet_workflows
    assert any("finresearch:outage" in m for m in S.markers)


def test_invalid_settings_are_refused() -> None:
    for bad in (
        {"markers": ()},
        {"markers": ("",)},
        {"recovered_label": SENT},
        {"digest_weekday": 7},
        {"digest_hour": 24},
        {"max_chars": 10},
        {"telegram_api": "http://api.telegram.org"},
    ):
        with pytest.raises(ValueError):  # noqa: PT011
            replace(S, **bad)  # type: ignore[arg-type]


def test_milestones_load(tmp_path: Path) -> None:
    assert all(isinstance(m.day, date) for m in load_milestones())
    p = tmp_path / "m.toml"
    p.write_text('[[milestone]]\ndate = 2026-12-04\nwhat = "核对 2.10"\n', encoding="utf-8")
    assert load_milestones(p) == [Milestone(date(2026, 12, 4), "核对 2.10")]
    p.write_text('[[milestone]]\ndate = 2026-12-04T10:00:00Z\nwhat = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="plain date"):
        load_milestones(p)


# ---------------------------------------------------------------- deciding what to send
def test_which_issues_are_announced_by_hand() -> None:
    issues = [
        issue(5, OUTAGE),  # new outage: announce
        issue(3, QUALITY),  # new quality reminder: announce, listed before 5
        issue(4, OUTAGE, labels=(SENT,)),  # already announced
        issue(6, "someone's question"),  # not an alert
        issue(7, OUTAGE, is_open=False),  # closed before it was ever announced
    ]
    assert [i.number for i in to_announce(issues, S)] == [3, 5]


def test_which_recoveries_are_announced_by_hand() -> None:
    issues = [
        issue(8, OUTAGE, is_open=False, labels=(SENT,)),  # closed after the alert: announce
        issue(9, OUTAGE, is_open=False, labels=(SENT, BACK)),  # recovery already announced
        issue(10, OUTAGE, labels=(SENT,)),  # still open
        issue(11, OUTAGE, is_open=False),  # never announced, so no recovery either
    ]
    assert [i.number for i in to_recover(issues, S)] == [8]


def test_the_weekly_cut_off_by_hand() -> None:
    # 2026-11-30 is a Monday; the cut-off is Monday 01:00 UTC
    assert digest_cutoff(utc(2026, 11, 30, 0, 30), 0, 1) == utc(2026, 11, 23, 1)
    assert digest_cutoff(utc(2026, 11, 30, 1), 0, 1) == utc(2026, 11, 30, 1)
    assert digest_cutoff(utc(2026, 12, 2, 15), 0, 1) == utc(2026, 11, 30, 1)  # Wednesday
    assert digest_cutoff(utc(2026, 11, 29, 23, 59), 0, 1) == utc(2026, 11, 23, 1)  # Sunday
    assert digest_cutoff(utc(2026, 12, 2, 15), 2, 9) == utc(2026, 12, 2, 9)  # Wednesday 09:00


def test_the_digest_is_due_once_a_week_by_hand() -> None:
    cut = utc(2026, 11, 30, 1)
    assert digest_due(cut, [])
    assert digest_due(cut, [utc(2026, 11, 30, 0, 59)])  # started before the cut-off
    assert not digest_due(cut, [utc(2026, 11, 30, 1)])  # this week's was sent


def test_tally_by_hand() -> None:
    runs = [
        Run("采集", utc(2026, 11, 29, 10), "success"),
        Run("采集", utc(2026, 11, 29, 14), "failure"),
        Run("采集", utc(2026, 11, 29, 18), "success"),
        Run("监控", utc(2026, 11, 29, 20), "timed_out"),
        Run("监控", utc(2026, 11, 28), "success"),
        Run("监控", utc(2026, 11, 29, 21), None),  # still running: not counted
        Run("异地备份", utc(2026, 11, 29), "cancelled"),  # not counted, so not listed
        Run("通知", utc(2026, 11, 29), "failure"),  # quiet
    ]
    t = tally(runs, S.quiet_workflows)
    assert t == {"监控": Tally(1, 1, True), "采集": Tally(2, 1, False)}
    assert (t["监控"].light, t["采集"].light, Tally(3, 0, False).light) == ("🔴", "🟡", "🟢")


def test_upcoming_and_clip_by_hand() -> None:
    ms = [
        Milestone(date(2026, 12, 4), "b"),
        Milestone(date(2026, 11, 29), "past"),
        Milestone(date(2026, 11, 30), "a"),
        Milestone(date(2027, 1, 1), "c"),
    ]
    assert [m.what for m in upcoming(ms, date(2026, 11, 30), 2)] == ["a", "b"]
    assert clip("short", 100) == "short"
    long = clip("字" * 100, 40)
    assert len(long) == 40
    assert long.startswith("字")
    assert long.endswith("详情去 GitHub 看）")


# ---------------------------------------------------------------- the digest text
NOW = utc(2026, 11, 30, 2)


def test_the_digest_by_hand() -> None:
    runs = [
        Run("采集", utc(2026, 11, 29, 10), "success"),
        Run("采集", utc(2026, 11, 29, 14), "failure"),
        Run("采集", utc(2026, 11, 29, 18), "success"),
        Run("监控", utc(2026, 11, 28), "success"),
        Run("监控", utc(2026, 11, 29, 20), "failure"),
    ]
    pulls = [
        Pull(132, "Phase 2.3 acceptance check: passed", "https://x/pull/132", draft=False),
        Pull(133, "Telegram notifications", "https://x/pull/133", draft=True),
    ]
    text = digest(NOW, runs, pulls, [], [Milestone(date(2026, 12, 4), "核对 2.10")], S)
    assert text == "\n".join(
        [
            "📋 每周简报（11-23 至 11-30 UTC）",
            "",
            "一句话：有工作流最近一次运行失败，见红绿灯。",
            "",
            "红绿灯（最近 7 天的自动运行）",
            "🔴 监控：成功 1，失败 1，最近一次失败",
            "🟡 采集：成功 2，失败 1",
            "",
            "要你做的事",
            "· 合并：#132 Phase 2.3 acceptance check: passed\n  https://x/pull/132",
            "",
            "接下来",
            "· AI 还在做：#133 Telegram notifications",
            "· 12-04 核对 2.10",
            "",
            "不要做",
            S.dont,
        ]
    )


def test_the_digest_with_an_open_alert_and_nothing_else() -> None:
    alert = Issue(
        140, "数据中断：deribit.book_summary", "https://x/issues/140", True, frozenset(), OUTAGE
    )
    text = digest(NOW, [], [], [alert], [], S)
    assert text == "\n".join(
        [
            "📋 每周简报（11-23 至 11-30 UTC）",
            "",
            "一句话：有 1 个提醒问题还开着，系统在自动处理，见红绿灯。",
            "",
            "红绿灯（最近 7 天的自动运行）",
            "⚪ 最近没有自动运行的记录",
            "🔴 开着的提醒：#140 数据中断：deribit.book_summary\n  https://x/issues/140",
            "",
            "要你做的事",
            "没有。",
            "",
            "接下来",
            "没有排定的日期。",
            "",
            "不要做",
            S.dont,
        ]
    )


def test_the_digest_sentence_when_all_is_well() -> None:
    ok = [Run("采集", utc(2026, 11, 29), "success")]
    ready = [Pull(1, "t", "u", draft=False)]
    assert "一句话：一切正常；有 1 个拉取请求等你合并。" in digest(NOW, ok, ready, [], [], S)
    assert "没有要你做的事" in digest(NOW, ok, [], [], [], S)


# ---------------------------------------------------------------- one run, with fakes
class FakeRepo:
    def __init__(
        self,
        open_issues: list[Issue],
        closed: list[Issue] | None = None,
        starts: list[datetime] | None = None,
    ) -> None:
        self.issues = open_issues
        self.closed = closed or []
        self.starts = starts or []
        self.labelled: list[tuple[int, str]] = []
        self.since: list[datetime] = []

    def open_issues(self) -> list[Issue]:
        return self.issues

    def closed_sent(self, since: datetime) -> list[Issue]:
        self.since.append(since)
        return self.closed

    def add_label(self, number: int, label: str) -> None:
        self.labelled.append((number, label))

    def runs_since(self, since: datetime) -> list[Run]:
        return [Run("采集", since, "success")]

    def own_starts(self, since: datetime, current_run: int) -> list[datetime]:
        assert current_run == 99
        self.since.append(since)
        return self.starts

    def open_pulls(self) -> list[Pull]:
        return []


class FakeTelegram:
    def __init__(self, *, fail: bool = False) -> None:
        self.sent: list[str] = []
        self.fail = fail

    def send(self, text: str) -> None:
        if self.fail:
            raise NotifyError("Telegram: HTTP 400: Bad Request: chat not found")
        self.sent.append(text)


AFTER_CUT = [utc(2026, 11, 30, 1, 30)]  # this week's digest already went out


def test_a_run_announces_new_alerts_and_recoveries_once() -> None:
    repo = FakeRepo(
        [issue(5, OUTAGE), issue(4, OUTAGE, labels=(SENT,))],
        closed=[issue(3, OUTAGE, is_open=False, labels=(SENT,))],
        starts=AFTER_CUT,
    )
    tg = FakeTelegram()
    done = run(repo, tg, S, [], NOW, test=False, current_run=99)
    assert len(tg.sent) == 2
    assert tg.sent[0].startswith("🔴 出事了：开了 1 个提醒问题\n· #5 问题 5")
    assert tg.sent[1] == "🟢 已恢复：1 个提醒问题已关闭\n· #3 问题 3\n  https://x/issues/3"
    assert repo.labelled == [(5, SENT), (3, BACK)]
    assert done == ["推送了 1 个新的提醒问题", "推送了 1 个已恢复的问题"]
    # recoveries are looked for 30 days back; earlier runs from the cut-off minus 2 days
    assert repo.since == [utc(2026, 10, 31, 2), utc(2026, 11, 28, 1)]


def test_a_failed_send_labels_nothing_so_the_next_run_retries() -> None:
    repo = FakeRepo([issue(5, OUTAGE)], starts=AFTER_CUT)
    with pytest.raises(NotifyError):
        run(repo, FakeTelegram(fail=True), S, [], NOW, test=False, current_run=99)
    assert repo.labelled == []


def test_the_digest_goes_out_with_the_first_run_after_the_cut_off() -> None:
    before = [utc(2026, 11, 30, 0, 50)]  # the only earlier run started before 01:00
    tg = FakeTelegram()
    assert run(FakeRepo([], starts=before), tg, S, [], NOW, test=False, current_run=99) == [
        "推送了周报"
    ]
    assert tg.sent[0].startswith("📋 每周简报")
    quiet = FakeTelegram()
    assert run(FakeRepo([], starts=AFTER_CUT), quiet, S, [], NOW, test=False, current_run=99) == []
    assert quiet.sent == []


def test_a_manual_run_sends_a_test_message_and_a_digest() -> None:
    tg = FakeTelegram()
    done = run(FakeRepo([], starts=AFTER_CUT), tg, S, [], NOW, test=True, current_run=99)
    assert tg.sent[0] == TEST_MESSAGE
    assert tg.sent[1].startswith("📋 每周简报")
    assert done == ["推送了测试消息", "推送了周报"]


# ---------------------------------------------------------------- the HTTP layer, without a network
TOKEN = "123456:not-a-real-token"  # noqa: S105 -- a made-up token for the tests
CHAT = "424242"


def test_telegram_sends_plain_text_to_the_chat() -> None:
    seen: list[urllib.request.Request] = []

    def fetch(req: urllib.request.Request, timeout: float) -> bytes:
        seen.append(req)
        assert timeout == S.telegram_timeout
        return b'{"ok": true, "result": {}}'

    Telegram(S.telegram_api, TOKEN, CHAT, S.telegram_timeout, fetch).send("你好")
    req = seen[0]
    assert req.full_url == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert req.get_method() == "POST"
    assert isinstance(req.data, bytes)
    assert json.loads(req.data) == {
        "chat_id": CHAT,
        "text": "你好",
        "link_preview_options": {"is_disabled": True},
    }


def test_telegram_errors_never_carry_the_token_or_the_chat() -> None:
    def refused(req: urllib.request.Request, timeout: float) -> bytes:
        body = io.BytesIO(b'{"ok": false, "description": "Bad Request: chat not found"}')
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", None, body)  # type: ignore[arg-type]

    with pytest.raises(NotifyError) as err:
        Telegram(S.telegram_api, TOKEN, CHAT, 1.0, refused).send("x")
    assert str(err.value) == "Telegram: HTTP 400: Bad Request: chat not found"
    assert TOKEN not in str(err.value)
    assert CHAT not in str(err.value)
    assert err.value.__cause__ is None
    assert err.value.__suppress_context__

    def not_ok(req: urllib.request.Request, timeout: float) -> bytes:
        return b'{"ok": false, "description": "Too Many Requests"}'

    with pytest.raises(NotifyError, match="Too Many Requests"):
        Telegram(S.telegram_api, TOKEN, CHAT, 1.0, not_ok).send("x")


def test_github_reads_every_page_and_skips_pull_requests() -> None:
    s = replace(S, per_page=2)
    pages = {
        1: [
            {
                "number": 1,
                "title": "a",
                "html_url": "u1",
                "state": "open",
                "labels": [],
                "body": OUTAGE,
            },
            {"number": 2, "title": "pr", "html_url": "u2", "state": "open", "pull_request": {}},
        ],
        2: [
            {
                "number": 3,
                "title": "c",
                "html_url": "u3",
                "state": "open",
                "labels": [{"name": SENT}],
            }
        ],
    }
    urls: list[str] = []

    def fetch(req: urllib.request.Request, timeout: float) -> bytes:
        urls.append(req.full_url)
        assert req.get_header("Authorization") == "Bearer gh-token"
        page = int(req.full_url.rsplit("page=", 1)[1])
        return json.dumps(pages[page]).encode()

    gh = GitHub("https://api.github.invalid", "o/r", "gh-token", s, fetch)
    got = gh.open_issues()
    assert [i.number for i in got] == [1, 3]
    assert got[1].labels == frozenset({SENT})
    assert got[1].body == ""
    assert urls == [
        "https://api.github.invalid/repos/o/r/issues?state=open&per_page=2&page=1",
        "https://api.github.invalid/repos/o/r/issues?state=open&per_page=2&page=2",
    ]


def test_github_labels_and_runs() -> None:
    calls: list[tuple[str, str, bytes | None]] = []
    workflows = {"workflows": [{"path": ".github/workflows/notify.yml", "name": "通知"}]}
    runs = {
        "workflow_runs": [
            {
                "id": 99,
                "name": "a run title",
                "path": ".github/workflows/notify.yml",
                "created_at": "2026-11-30T01:05:00Z",
                "run_started_at": "2026-11-30T01:06:00Z",
                "conclusion": "success",
            },
            {
                "id": 98,
                "name": "another title",
                "path": ".github/workflows/gone.yml",
                "created_at": "2026-11-30T01:00:00Z",
                "run_started_at": "2026-11-30T01:01:00Z",
                "conclusion": "success",
            },
        ]
    }

    def fetch(req: urllib.request.Request, timeout: float) -> bytes:
        data = req.data if isinstance(req.data, bytes) else None
        calls.append((req.get_method(), req.full_url, data))
        if req.get_method() == "POST":
            return b"[]"
        if "/actions/workflows?" in req.full_url:
            return json.dumps(workflows).encode()
        return json.dumps(runs).encode()

    gh = GitHub("https://api.github.invalid", "o/r", "t", S, fetch)
    gh.add_label(5, SENT)
    assert calls[0] == (
        "POST",
        "https://api.github.invalid/repos/o/r/issues/5/labels",
        json.dumps({"labels": [SENT]}).encode(),
    )
    # the current run (99) is left out; created >= the given time, in GitHub's query syntax
    assert gh.own_starts(utc(2026, 11, 28, 1), 99) == [utc(2026, 11, 30, 1, 1)]
    assert "status=success&created=%3E%3D2026-11-28T01%3A00%3A00Z" in calls[1][1]
    # runs are named after their workflow, not their title; an unknown workflow keeps its path
    assert gh.runs_since(utc(2026, 11, 23)) == [
        Run("通知", utc(2026, 11, 30, 1, 5), "success"),
        Run(".github/workflows/gone.yml", utc(2026, 11, 30, 1), "success"),
    ]


def test_github_errors_name_the_call_only() -> None:
    def down(req: urllib.request.Request, timeout: float) -> bytes:
        raise urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", None, None)  # type: ignore[arg-type]

    with pytest.raises(NotifyError) as err:
        GitHub("https://api.github.invalid", "o/r", "gh-secret", S, down).open_pulls()
    assert str(err.value) == "GitHub GET /pulls: HTTP 502"


# ---------------------------------------------------------------- the entry point
def test_without_secrets_it_skips_quietly(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="notify")
    assert main([], {"GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t"}) == 0
    assert "跳过" in caplog.text
    assert main([], {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": CHAT}) == 1
