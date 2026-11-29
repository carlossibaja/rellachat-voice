"""Voice engine selection (VOICE_ENGINE) and the pipelines each engine builds (no network)."""

import asyncio

import pytest
from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, TTSSpeakFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.openai.realtime.events import SemanticTurnDetection
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

import rellachat.bot as bot_module
from rellachat import server
from rellachat.config import (
    DEFAULT_OPENAI_REALTIME_MODEL,
    ENGINE_CASCADE,
    ENGINE_OPENAI_REALTIME,
    Settings,
)
from rellachat.engine import (
    CASCADE_AUDIO_IN_SAMPLE_RATE,
    REALTIME_AUDIO_IN_SAMPLE_RATE,
    TRANSPORT_PHONE,
    TRANSPORT_WHATSAPP,
    EngineConfigError,
    build_engine,
    noise_filter_applies,
)
from rellachat.models import AgentConfig
from rellachat.phone import PhoneVoiceCall, TelnyxStart, build_serializer, phone_agent
from rellachat.prompts import CALL_STARTED_MARKER, OUTBOUND_CALL_STARTED_MARKER
from rellachat.usage import CallUsage, SttAudioMeter

ENGINE_ENV = (
    "VOICE_ENGINE",
    "OPENAI_API_KEY",
    "OPENAI_REALTIME_MODEL",
    "OPENAI_REALTIME_EAGERNESS",
    "NOISE_FILTER",
)


def realtime_settings(**overrides) -> Settings:
    data = {
        "voice_engine": ENGINE_OPENAI_REALTIME,
        "openai_api_key": "sk-test",
        "cartesia_api_key": "ck-test",
        "cartesia_voice_id": "voice-default",
    }
    data.update(overrides)
    return Settings(**data)


def agent(**overrides) -> AgentConfig:
    data = {
        "id": 7,
        "name": "Sofía",
        "identity_name": "Sofía",
        "company_name": "Rella",
        "purpose": "appointments",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "agendar_cita",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    }
    data.update(overrides)
    return AgentConfig(**data)


def engine_for(settings: Settings, **overrides):
    return build_engine(
        settings,
        system_prompt="Eres Sofía.",
        language_code=overrides.get("language", "es"),
        voice_id=overrides.get("voice_id", "voice-agent"),
        usage=CallUsage(),
        label="t-1",
    )


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENGINE_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ----------------------------------------------------------------- settings


def test_the_engine_defaults_to_cascade(clean_env):
    settings = Settings.from_env()
    assert settings.voice_engine == ENGINE_CASCADE
    assert not settings.uses_openai_realtime
    assert settings.noise_filter == "all"
    assert settings.config_errors() == []


def test_voice_engine_selects_openai_realtime_with_its_model(clean_env):
    clean_env.setenv("VOICE_ENGINE", " OpenAI_Realtime ")
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    settings = Settings.from_env()
    assert settings.uses_openai_realtime
    assert settings.openai_realtime_model == DEFAULT_OPENAI_REALTIME_MODEL

    clean_env.setenv("OPENAI_REALTIME_MODEL", "gpt-realtime-mini")
    assert Settings.from_env().openai_realtime_model == "gpt-realtime-mini"


def test_realtime_answers_eagerly_by_default_and_the_eagerness_is_configurable(clean_env):
    # "auto" (OpenAI's default) waits seconds when unsure the caller finished: calls felt slow
    assert Settings.from_env().openai_realtime_eagerness == "high"
    assert (
        engine_for(
            realtime_settings()
        ).llm._settings.session_properties.audio.input.turn_detection.eagerness
        == "high"
    )

    clean_env.setenv("OPENAI_REALTIME_EAGERNESS", "Medium")
    assert Settings.from_env().openai_realtime_eagerness == "medium"

    clean_env.setenv("OPENAI_REALTIME_EAGERNESS", "instant")
    assert Settings.from_env().openai_realtime_eagerness == "high"


def test_an_unknown_engine_or_noise_filter_falls_back_to_the_defaults(clean_env):
    clean_env.setenv("VOICE_ENGINE", "gemini")
    clean_env.setenv("NOISE_FILTER", "sometimes")
    settings = Settings.from_env()
    assert settings.voice_engine == ENGINE_CASCADE
    assert settings.noise_filter == "all"


def test_realtime_without_an_openai_key_is_a_config_error(clean_env):
    clean_env.setenv("VOICE_ENGINE", "openai_realtime")
    assert Settings.from_env().config_errors() == [
        "VOICE_ENGINE=openai_realtime needs OPENAI_API_KEY"
    ]


def test_the_server_refuses_to_start_realtime_without_an_openai_key(clean_env):
    clean_env.setenv("VOICE_ENGINE", "openai_realtime")
    errors = []
    clean_env.setattr(server.logger, "error", lambda message: errors.append(message))
    with pytest.raises(SystemExit) as exit_info:
        server.main()
    assert exit_info.value.code == 1
    assert "OPENAI_API_KEY" in errors[0]


# ------------------------------------------------------------------ engines


def test_the_realtime_engine_hears_the_caller_and_writes_text_for_cartesia():
    engine = engine_for(realtime_settings())

    assert engine.realtime
    assert isinstance(engine.llm, OpenAIRealtimeLLMService)
    assert engine.llm._settings.model == DEFAULT_OPENAI_REALTIME_MODEL
    assert engine.llm._settings.system_instruction == "Eres Sofía."
    session = engine.llm._settings.session_properties
    assert session.output_modalities == ["text"]
    assert isinstance(session.audio.input.turn_detection, SemanticTurnDetection)
    assert session.audio.input.transcription.language == "es"
    assert session.audio.input.transcription.model == "gpt-realtime-whisper"
    assert isinstance(engine.tts, CartesiaTTSService)
    assert engine.tts._settings.voice == "voice-agent"
    # No Cartesia STT, no STT meter, no Silero: OpenAI's semantic VAD ends the turns
    assert engine.before_user_aggregator == []
    assert engine.user_params is None
    assert engine.audio_in_sample_rate == REALTIME_AUDIO_IN_SAMPLE_RATE == 24000


def test_the_realtime_engine_uses_the_configured_model_and_the_agent_language():
    engine = engine_for(
        realtime_settings(openai_realtime_model="gpt-realtime-mini"), language="en-US"
    )
    assert engine.llm._settings.model == "gpt-realtime-mini"
    assert engine.llm._settings.session_properties.audio.input.transcription.language == "en"


def test_the_realtime_engine_needs_an_openai_key():
    with pytest.raises(EngineConfigError):
        engine_for(realtime_settings(openai_api_key=""))


def test_the_cascade_engine_is_unchanged():
    engine = engine_for(Settings(anthropic_api_key="a", cartesia_api_key="c"))

    assert not engine.realtime
    assert isinstance(engine.llm, AnthropicLLMService)
    assert isinstance(engine.tts, CartesiaTTSService)
    meter, stt = engine.before_user_aggregator
    assert isinstance(meter, SttAudioMeter)
    assert isinstance(stt, CartesiaSTTService)
    assert isinstance(engine.user_params.vad_analyzer, SileroVADAnalyzer)
    assert engine.audio_in_sample_rate == CASCADE_AUDIO_IN_SAMPLE_RATE == 16000


# ------------------------------------------------------------ noise filter


@pytest.mark.parametrize(
    ("engine", "mode", "whatsapp", "phone"),
    [
        (ENGINE_CASCADE, "all", True, True),
        (ENGINE_CASCADE, "whatsapp", True, False),
        (ENGINE_CASCADE, "off", False, False),
        (ENGINE_OPENAI_REALTIME, "all", True, False),
        (ENGINE_OPENAI_REALTIME, "whatsapp", True, False),
        (ENGINE_OPENAI_REALTIME, "off", False, False),
    ],
)
def test_noise_filter_by_engine_mode_and_transport(engine, mode, whatsapp, phone):
    settings = Settings(voice_engine=engine, noise_filter=mode)
    assert noise_filter_applies(settings, TRANSPORT_WHATSAPP) is whatsapp
    assert noise_filter_applies(settings, TRANSPORT_PHONE) is phone


class FakeWebSocket:
    headers: dict = {}


class FakeApi:
    async def answered(self, _call_uuid):
        return True


def phone_call(settings: Settings, direction: str = "inbound") -> PhoneVoiceCall:
    return PhoneVoiceCall(
        settings=settings,
        api=FakeApi(),
        agent=phone_agent(agent(), direction),
        websocket=FakeWebSocket(),
        serializer=build_serializer(TelnyxStart("st-1", "v2:ccid-1", "PCMU"), "KEY"),
        call_uuid="ph-1",
        contact_name="Ana",
    )


def test_realtime_phone_calls_get_no_rnnoise_but_cascade_ones_keep_it():
    realtime = phone_call(realtime_settings())._create_transport()
    cascade = phone_call(Settings())._create_transport()
    assert realtime._params.audio_in_filter is None
    assert isinstance(cascade._params.audio_in_filter, RNNoiseFilter)


def test_realtime_whatsapp_calls_keep_rnnoise_by_default():
    call = phone_call(realtime_settings())
    assert isinstance(call._caller_audio_filter(TRANSPORT_WHATSAPP), RNNoiseFilter)


# ---------------------------------------------------------------- pipeline


class CapturingWorker:
    def __init__(self, pipeline, params, **_kwargs):
        self.pipeline = pipeline
        self.params = params
        self.frames = []
        self.handlers = {}

    def event_handler(self, name):
        def register(handler):
            self.handlers[name] = handler
            return handler

        return register

    async def queue_frames(self, frames):
        self.frames.extend(frames)


class IdleRunner:
    def __init__(self, **_kwargs):
        pass

    async def add_workers(self, *_workers):
        return None

    async def run(self):
        return None


def build_pipeline(call: PhoneVoiceCall, monkeypatch) -> CapturingWorker:
    monkeypatch.setattr(bot_module, "PipelineWorker", CapturingWorker)
    monkeypatch.setattr(bot_module, "WorkerRunner", IdleRunner)
    asyncio.run(call._run_pipeline())
    return call._worker


def processors(worker: CapturingWorker) -> list:
    return list(worker.pipeline.processors)


def test_the_realtime_pipeline_wires_openai_into_cartesia_with_the_tools(monkeypatch):
    call = phone_call(realtime_settings())
    worker = build_pipeline(call, monkeypatch)
    procs = processors(worker)

    llm = next(p for p in procs if isinstance(p, OpenAIRealtimeLLMService))
    tts = next(p for p in procs if isinstance(p, CartesiaTTSService))
    assert procs.index(llm) < procs.index(tts)
    assert not any(isinstance(p, CartesiaSTTService | SttAudioMeter) for p in procs)
    assert not any(isinstance(p, AnthropicLLMService) for p in procs)
    assert worker.params.audio_in_sample_rate == 24000
    # The same tools as the cascade, registered on the realtime service
    assert {"end_call", "agendar_cita"} <= set(llm._functions)


def test_the_cascade_pipeline_keeps_cartesia_stt_and_claude(monkeypatch):
    worker = build_pipeline(phone_call(Settings()), monkeypatch)
    procs = processors(worker)
    assert any(isinstance(p, CartesiaSTTService) for p in procs)
    assert any(isinstance(p, AnthropicLLMService) for p in procs)
    assert worker.params.audio_in_sample_rate == 16000


def test_a_realtime_inbound_call_asks_the_model_for_the_exact_greeting(monkeypatch):
    call = phone_call(realtime_settings())
    build_pipeline(call, monkeypatch)

    opening = call._opening_message()
    assert opening.startswith(CALL_STARTED_MARKER)
    assert "«Hola, te habla Sofía de Rella. ¿En qué te puedo ayudar?»" in opening

    asyncio.run(call._on_media_connected())
    assert len(call._worker.frames) == 1
    assert isinstance(call._worker.frames[0], LLMRunFrame)


def test_a_cascade_inbound_call_still_speaks_the_greeting_with_tts(monkeypatch):
    call = phone_call(Settings())
    build_pipeline(call, monkeypatch)
    assert call._opening_message() == CALL_STARTED_MARKER

    asyncio.run(call._on_media_connected())
    assert isinstance(call._worker.frames[0], TTSSpeakFrame)


def test_a_realtime_outbound_call_opens_with_the_outbound_marker():
    call = phone_call(realtime_settings(), direction="outbound")
    assert call._opening_message() == OUTBOUND_CALL_STARTED_MARKER


# ------------------------------------------------------------------- usage


def test_openai_realtime_usage_is_net_of_cache_and_reports_audio_tokens():
    usage = CallUsage()
    usage.add_metrics(
        LLMUsageMetricsData(
            processor="OpenAIRealtimeLLMService#0",
            model="gpt-realtime-2.1",
            value=LLMTokenUsage(
                prompt_tokens=1000,
                completion_tokens=50,
                total_tokens=1050,
                cache_read_input_tokens=600,
                input_audio_tokens=300,
                output_audio_tokens=0,
            ),
        )
    )
    assert usage.to_payload()["llm"] == [
        {
            "model": "gpt-realtime-2.1",
            "input_tokens": 400,
            "output_tokens": 50,
            "cache_read_input_tokens": 600,
            "cache_creation_input_tokens": 0,
            "input_audio_tokens": 300,
            "output_audio_tokens": 0,
        }
    ]


@pytest.mark.parametrize("settings", [realtime_settings(), Settings()], ids=["realtime", "cascade"])
def test_both_engines_hand_the_worker_errors_to_the_tts_failure_check(monkeypatch, settings):
    call = phone_call(settings)
    worker = build_pipeline(call, monkeypatch)
    assert "on_pipeline_error" in worker.handlers
    assert call._tts in processors(worker)
    assert call._tts_provider == "cartesia"
