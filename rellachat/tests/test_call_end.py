"""Ending a call always reaches the API, even when the summary, the API or the shutdown stalls."""

import asyncio

import httpx
import pytest
from loguru import logger

import rellachat.bot as bot_module
from rellachat import api_client
from rellachat.api_client import RellachatApi
from rellachat.bot import VoiceCall, WhatsAppLeg
from rellachat.config import Settings
from rellachat.models import AgentConfig


class FakeApi:
    def __init__(self):
        self.ended_calls: list[dict] = []

    async def answered(self, call_uuid):
        return True

    async def ended(
        self, call_uuid, transcript, summary, duration, usage=None, end_reason=None, end_detail=None
    ):
        self.ended_calls.append({"uuid": call_uuid, "summary": summary})
        return True


class FakeConnection:
    pc_id = "fake-pc"

    async def disconnect(self):
        pass


def whatsapp_call(api, whatsapp: WhatsAppLeg | None = None) -> VoiceCall:
    return VoiceCall(
        settings=Settings(),
        api=api,
        agent=AgentConfig(id=7, name="Sofía", identity_name="Sofía", company_name="Rella"),
        connection=FakeConnection(),
        call_uuid="wa-1",
        whatsapp=whatsapp,
    )


async def run_live(call: VoiceCall) -> asyncio.Task:
    """Runs the call with a stub pipeline that stays live until the runner is cancelled.

    It ignores ``EndWorkerFrame``: a graceful shutdown that never finishes.
    """

    async def live_until_cancelled():
        call._mark_answered()
        while not call._stop_requested:
            await asyncio.sleep(0.01)

    call._run_pipeline = live_until_cancelled
    task = asyncio.create_task(call.run())
    await asyncio.sleep(0.02)
    return task


@pytest.fixture
def fake_summary(monkeypatch):
    async def summary(*_args, **_kwargs):
        return "Resumen"

    monkeypatch.setattr(bot_module, "summarize_call", summary)


# ------------------------------------------------------------------ summary


def test_ended_is_sent_without_a_summary_when_the_summary_hangs(monkeypatch):
    async def hanging_summary(*_args, **_kwargs):
        await asyncio.sleep(30)
        return "never"

    monkeypatch.setattr(bot_module, "summarize_call", hanging_summary)
    monkeypatch.setattr(bot_module, "SUMMARY_TIMEOUT_SECS", 0.05)

    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        task = await run_live(call)
        await call.hangup()
        await asyncio.wait_for(task, timeout=2)

        assert api.ended_calls == [{"uuid": "wa-1", "summary": ""}]

    asyncio.run(scenario())


# ----------------------------------------------------------------- watchdog


class FakeLLM:
    def __init__(self):
        self.frames = []

    async def push_frame(self, frame):
        self.frames.append(frame)


class FakeParams:
    def __init__(self):
        self.llm = FakeLLM()
        self.results = []

    async def result_callback(self, result, properties=None):
        self.results.append(result)


def test_end_call_hangs_up_when_the_graceful_shutdown_stalls(fake_summary, monkeypatch):
    monkeypatch.setattr(bot_module, "END_CALL_WATCHDOG_SECS", 0.05)

    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        task = await run_live(call)
        params = FakeParams()
        await call._handle_end_call(params)

        assert len(params.llm.frames) == 1
        await asyncio.wait_for(task, timeout=2)
        assert api.ended_calls == [{"uuid": "wa-1", "summary": "Resumen"}]

    asyncio.run(scenario())


def test_the_watchdog_does_nothing_once_the_call_ended(fake_summary, monkeypatch):
    monkeypatch.setattr(bot_module, "END_CALL_WATCHDOG_SECS", 0.05)

    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        task = await run_live(call)
        await call._handle_end_call(FakeParams())
        await call.hangup()
        await asyncio.wait_for(task, timeout=2)
        cancels = []

        async def record_cancel():
            cancels.append(True)

        call._cancel_runner = record_cancel
        await asyncio.sleep(0.1)
        assert cancels == []
        assert len(api.ended_calls) == 1

    asyncio.run(scenario())


# ------------------------------------------------------------ Meta terminate


class FakeWhatsAppApi:
    def __init__(self, reply):
        self.reply = reply
        self.terminated: list[str] = []

    async def terminate_call_to_whatsapp(self, call_id):
        self.terminated.append(call_id)
        return self.reply


class FakeWhatsAppClient:
    def __init__(self, reply):
        self._whatsapp_api = FakeWhatsAppApi(reply)


def test_a_meta_terminate_error_is_logged(fake_summary):
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")

    async def scenario():
        api = FakeApi()
        client = FakeWhatsAppClient({"error": {"message": "Call not found", "code": 138006}})
        call = whatsapp_call(api, WhatsAppLeg(client=client, call_id="wacid-1"))
        task = await run_live(call)
        await call.hangup()
        await asyncio.wait_for(task, timeout=2)

        assert client._whatsapp_api.terminated == ["wacid-1"]
        assert len(api.ended_calls) == 1

    try:
        asyncio.run(scenario())
    finally:
        logger.remove(sink)
    assert any("Meta terminate failed" in m and "Call not found" in m for m in messages)


# ---------------------------------------------------------------- api retry


class FlakyClient:
    """Stands in for httpx.AsyncClient: replies (or raises) from ``script`` in order."""

    script: list = []
    calls: list[dict] = []

    def __init__(self, timeout):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json, headers):
        FlakyClient.calls.append({"url": url})
        step = FlakyClient.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def flaky_http(monkeypatch):
    FlakyClient.calls = []
    monkeypatch.setattr(api_client.httpx, "AsyncClient", FlakyClient)
    monkeypatch.setattr(api_client, "ENDED_RETRY_DELAYS", (0, 0))
    return FlakyClient


def test_ended_is_retried_until_the_api_takes_it(flaky_http):
    flaky_http.script = [
        httpx.ConnectError("refused"),
        httpx.Response(503, text="down"),
        httpx.Response(200, json={"ok": True}),
    ]
    api = RellachatApi("http://api.test/api", "s")

    assert asyncio.run(api.ended("u-1", [], "Resumen", 3)) is True
    assert len(flaky_http.calls) == 3


def test_ended_gives_up_after_the_last_attempt(flaky_http):
    flaky_http.script = [httpx.ReadTimeout("slow")] * 3
    api = RellachatApi("http://api.test/api", "s")

    assert asyncio.run(api.ended("u-1", [], "Resumen", 3)) is False
    assert len(flaky_http.calls) == 3


def test_ended_is_not_retried_when_the_api_rejects_it(flaky_http):
    flaky_http.script = [httpx.Response(422, json={"message": "invalid"})]
    api = RellachatApi("http://api.test/api", "s")

    assert asyncio.run(api.ended("u-1", [], "Resumen", 3)) is False
    assert len(flaky_http.calls) == 1


def test_other_callbacks_are_not_retried(flaky_http):
    flaky_http.script = [httpx.Response(503, text="down")]
    api = RellachatApi("http://api.test/api", "s")

    assert asyncio.run(api.answered("u-1")) is False
    assert len(flaky_http.calls) == 1
