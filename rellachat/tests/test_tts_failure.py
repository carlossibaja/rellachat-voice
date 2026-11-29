"""A voice that stops working ends the call instead of leaving the caller in silence."""

import asyncio

import pytest
from pipecat.frames.frames import ErrorFrame
from pipecat.utils.errors import ErrorCategory

import rellachat.bot as bot_module
from rellachat import api_client
from rellachat.api_client import RellachatApi
from rellachat.bot import VoiceCall
from rellachat.config import Settings
from rellachat.models import AgentConfig
from rellachat.phone import PhoneVoiceCall, TelnyxStart, build_serializer, phone_agent
from rellachat.tts_failure import TTS_FAILED, TTS_QUOTA_EXCEEDED, classify_tts_error

# What CartesiaTTSService pushes when the account ran out of credits (production log)
QUOTA_ERROR = (
    "Error: {'type': 'error', 'context_id': 'ctx-1', 'status_code': 402, "
    "'error_code': 'quota_exceeded', 'title': 'Payment Required', "
    "'message': 'You have run out of credits.', 'done': True}"
)


class FakeTTS:
    """Stands in for the TTS processor: only identity and usability matter."""

    def __init__(self, usable: bool = True):
        self.is_usable = usable

    def __str__(self):
        return "CartesiaTTSService#0"


def error(text: str, processor=None, category: ErrorCategory | None = None) -> ErrorFrame:
    return ErrorFrame(error=text, processor=processor, category=category)


# ------------------------------------------------------------------ classify


def test_a_quota_error_from_the_tts_is_a_quota_failure():
    tts = FakeTTS()
    failure = classify_tts_error(error(QUOTA_ERROR, tts), tts, "cartesia")
    assert failure is not None
    assert failure.reason == TTS_QUOTA_EXCEEDED
    assert failure.detail.startswith("cartesia: ")
    assert "quota_exceeded" in failure.detail


def test_the_quota_category_alone_is_a_quota_failure():
    tts = FakeTTS()
    failure = classify_tts_error(error("Payment required", tts, ErrorCategory.QUOTA), tts, "azure")
    assert failure.reason == TTS_QUOTA_EXCEEDED


@pytest.mark.parametrize("category", [ErrorCategory.AUTHENTICATION, ErrorCategory.AUTHORIZATION])
def test_rejected_credentials_are_a_tts_failure(category):
    tts = FakeTTS()
    failure = classify_tts_error(error("Unauthorized", tts, category), tts, "cartesia")
    assert failure.reason == TTS_FAILED


def test_a_tts_that_can_no_longer_do_its_job_is_a_tts_failure():
    tts = FakeTTS(usable=False)
    failure = classify_tts_error(
        error("3 consecutive TTS contexts completed with no audio", tts), tts, "cartesia"
    )
    assert failure.reason == TTS_FAILED


def test_a_single_silent_context_is_not_a_failure():
    tts = FakeTTS()
    assert (
        classify_tts_error(error("TTS context c-9 completed with no audio", tts), tts, "x") is None
    )


def test_errors_from_other_processors_are_ignored():
    tts = FakeTTS()
    assert classify_tts_error(error(QUOTA_ERROR, FakeTTS()), tts, "cartesia") is None
    assert classify_tts_error(error(QUOTA_ERROR, None), tts, "cartesia") is None


def test_the_detail_is_short():
    tts = FakeTTS()
    failure = classify_tts_error(error(QUOTA_ERROR + "x" * 2000, tts), tts, "cartesia")
    assert len(failure.detail) <= 300


# ---------------------------------------------------------------------- call


class FakeApi:
    def __init__(self):
        self.ended_calls: list[dict] = []
        self.answered_calls: list[str] = []

    async def answered(self, call_uuid):
        self.answered_calls.append(call_uuid)
        return True

    async def ended(
        self, call_uuid, transcript, summary, duration, usage=None, end_reason=None, end_detail=None
    ):
        self.ended_calls.append(
            {
                "uuid": call_uuid,
                "summary": summary,
                "end_reason": end_reason,
                "end_detail": end_detail,
            }
        )
        return True


class FakeConnection:
    pc_id = "fake-pc"

    async def disconnect(self):
        pass


class FakeWebSocket:
    headers: dict = {}


def base_agent() -> AgentConfig:
    return AgentConfig(id=7, name="Sofía", identity_name="Sofía", company_name="Rella")


def whatsapp_call(api) -> VoiceCall:
    return VoiceCall(
        settings=Settings(),
        api=api,
        agent=base_agent(),
        connection=FakeConnection(),
        call_uuid="wa-1",
    )


def phone_call(api) -> PhoneVoiceCall:
    return PhoneVoiceCall(
        settings=Settings(),
        api=api,
        agent=phone_agent(base_agent(), "inbound"),
        websocket=FakeWebSocket(),
        serializer=build_serializer(TelnyxStart("st-1", "v2:ccid-1", "PCMU"), "KEY"),
        call_uuid="ph-1",
    )


@pytest.fixture
def fake_summary(monkeypatch):
    async def summary(*_args, **_kwargs):
        return "Resumen"

    monkeypatch.setattr(bot_module, "summarize_call", summary)


async def run_live(call: VoiceCall, *frames: ErrorFrame) -> asyncio.Task:
    """Runs the call with a stub pipeline (live until stopped) and feeds it pipeline errors."""

    async def live_until_stopped():
        call._mark_answered()
        while not call._stop_requested:
            await asyncio.sleep(0.01)

    call._run_pipeline = live_until_stopped
    task = asyncio.create_task(call.run())
    await asyncio.sleep(0.02)
    for frame in frames:
        await call._on_pipeline_error(frame)
    return task


@pytest.mark.parametrize("make_call", [whatsapp_call, phone_call], ids=["whatsapp", "phone"])
def test_a_tts_quota_error_ends_the_call_and_reports_why(fake_summary, make_call):
    async def scenario():
        api = FakeApi()
        call = make_call(api)
        tts = FakeTTS()
        call._tts = tts
        task = await run_live(call, error(QUOTA_ERROR, tts), error(QUOTA_ERROR, tts))
        await asyncio.wait_for(task, timeout=2)

        assert len(api.ended_calls) == 1
        ended = api.ended_calls[0]
        assert ended["summary"] == "Resumen"
        assert ended["end_reason"] == TTS_QUOTA_EXCEEDED
        assert "quota_exceeded" in ended["end_detail"]

    asyncio.run(scenario())


def test_a_tts_that_became_unusable_ends_the_call_as_failed(fake_summary):
    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        tts = FakeTTS(usable=False)
        call._tts = tts
        task = await run_live(
            call, error("3 consecutive TTS contexts completed with no audio", tts)
        )
        await asyncio.wait_for(task, timeout=2)
        assert api.ended_calls[0]["end_reason"] == TTS_FAILED

    asyncio.run(scenario())


def test_a_single_silent_context_does_not_hang_up(fake_summary):
    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        tts = FakeTTS()
        call._tts = tts
        task = await run_live(call, error("TTS context c-1 completed with no audio", tts))
        await asyncio.sleep(0.05)
        assert not call._stop_requested
        assert api.ended_calls == []

        await call.hangup()
        await asyncio.wait_for(task, timeout=2)
        assert api.ended_calls[0]["end_reason"] is None

    asyncio.run(scenario())


def test_a_tts_failure_while_bridged_to_an_advisor_does_not_hang_up(fake_summary):
    async def scenario():
        api = FakeApi()
        call = whatsapp_call(api)
        tts = FakeTTS()
        call._tts = tts
        call.state = bot_module.CallState.BRIDGED
        task = await run_live(call, error(QUOTA_ERROR, tts))
        await asyncio.sleep(0.05)
        assert not call._stop_requested

        await call.hangup()
        await asyncio.wait_for(task, timeout=2)

    asyncio.run(scenario())


# ----------------------------------------------------------------------- api


class FakeClient:
    calls: list[dict] = []

    def __init__(self, timeout):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json, headers):
        import httpx

        FakeClient.calls.append({"url": url, "json": json})
        return httpx.Response(200, json={"ok": True})


def test_ended_carries_the_end_reason_only_when_there_is_one(monkeypatch):
    FakeClient.calls = []
    monkeypatch.setattr(api_client.httpx, "AsyncClient", FakeClient)
    api = RellachatApi("http://api.test/api", "s")

    asyncio.run(
        api.ended("u-1", [], "Resumen", 3, end_reason=TTS_QUOTA_EXCEEDED, end_detail="cartesia: x")
    )
    asyncio.run(api.ended("u-2", [], "Resumen", 3))

    assert FakeClient.calls[0]["json"]["end_reason"] == TTS_QUOTA_EXCEEDED
    assert FakeClient.calls[0]["json"]["end_detail"] == "cartesia: x"
    assert "end_reason" not in FakeClient.calls[1]["json"]
    assert "end_detail" not in FakeClient.calls[1]["json"]
