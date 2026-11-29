"""TTS provider selection (TTS_PROVIDER): Cartesia by default, ElevenLabs as the alternative."""

import pytest
from pipecat.frames.frames import ErrorFrame
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.utils.errors import ErrorCategory

from rellachat.bot import VoiceCall
from rellachat.config import (
    DEFAULT_ELEVENLABS_MODEL,
    ENGINE_CASCADE,
    ENGINE_OPENAI_REALTIME,
    TTS_PROVIDER_CARTESIA,
    TTS_PROVIDER_ELEVENLABS,
    Settings,
)
from rellachat.engine import build_engine, is_elevenlabs_voice
from rellachat.models import AgentConfig
from rellachat.tts_failure import TTS_FAILED, TTS_QUOTA_EXCEEDED, classify_tts_error
from rellachat.usage import CallUsage

TTS_ENV = ("TTS_PROVIDER", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID", "ELEVENLABS_MODEL")
# Same shapes as real ids: ElevenLabs voices are 20 alphanumerics, Cartesia voices are UUIDs
ELEVENLABS_VOICE = "21m00Tcm4TlvDq8ikWAM"
OTHER_ELEVENLABS_VOICE = "pNInz6obpgDQGcFmaJgB"
CARTESIA_VOICE = "a0e99841-438c-4a64-b679-ae501e7d6091"


@pytest.fixture
def clean_env(monkeypatch):
    for name in TTS_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def elevenlabs_settings(**overrides) -> Settings:
    data = {
        "tts_provider": TTS_PROVIDER_ELEVENLABS,
        "elevenlabs_api_key": "xi-key",
        "elevenlabs_voice_id": ELEVENLABS_VOICE,
        "openai_api_key": "sk-test",
    }
    data.update(overrides)
    return Settings(**data)


def engine_for(settings: Settings, voice_id: str | None = None, language: str = "es"):
    return build_engine(
        settings,
        system_prompt="Eres Sofía.",
        language_code=language,
        voice_id=voice_id,
        usage=CallUsage(),
        label="t-1",
    )


# ------------------------------------------------------------------ settings


def test_cartesia_is_the_default_provider(clean_env):
    settings = Settings.from_env()
    assert settings.tts_provider == TTS_PROVIDER_CARTESIA
    assert settings.elevenlabs_model == DEFAULT_ELEVENLABS_MODEL == "eleven_flash_v2_5"
    assert settings.config_errors() == []


def test_elevenlabs_settings_come_from_the_environment(clean_env):
    clean_env.setenv("TTS_PROVIDER", "ElevenLabs")
    clean_env.setenv("ELEVENLABS_API_KEY", " xi-key ")
    clean_env.setenv("ELEVENLABS_VOICE_ID", f" {ELEVENLABS_VOICE} ")
    clean_env.setenv("ELEVENLABS_MODEL", "eleven_turbo_v2_5")
    settings = Settings.from_env()
    assert settings.tts_provider == TTS_PROVIDER_ELEVENLABS
    assert settings.elevenlabs_api_key == "xi-key"
    assert settings.elevenlabs_voice_id == ELEVENLABS_VOICE
    assert settings.elevenlabs_model == "eleven_turbo_v2_5"
    assert settings.config_errors() == []


def test_an_unknown_provider_falls_back_to_cartesia(clean_env):
    clean_env.setenv("TTS_PROVIDER", "azure")
    assert Settings.from_env().tts_provider == TTS_PROVIDER_CARTESIA


def test_elevenlabs_without_a_key_is_a_config_error():
    errors = elevenlabs_settings(elevenlabs_api_key="").config_errors()
    assert errors == ["TTS_PROVIDER=elevenlabs needs ELEVENLABS_API_KEY"]


def test_elevenlabs_without_a_voice_is_a_config_error():
    errors = elevenlabs_settings(elevenlabs_voice_id="").config_errors()
    assert errors == ["TTS_PROVIDER=elevenlabs needs ELEVENLABS_VOICE_ID"]


def test_elevenlabs_keys_are_not_needed_with_cartesia():
    assert Settings(elevenlabs_api_key="", elevenlabs_voice_id="").config_errors() == []


# -------------------------------------------------------------------- engine


@pytest.mark.parametrize("engine", [ENGINE_CASCADE, ENGINE_OPENAI_REALTIME])
def test_both_engines_speak_with_elevenlabs_when_selected(engine):
    built = engine_for(elevenlabs_settings(voice_engine=engine))
    assert isinstance(built.tts, ElevenLabsTTSService)
    assert built.tts_provider == TTS_PROVIDER_ELEVENLABS
    assert built.tts._api_key == "xi-key"
    assert built.tts._settings.voice == ELEVENLABS_VOICE
    assert built.tts._settings.model == DEFAULT_ELEVENLABS_MODEL


@pytest.mark.parametrize("engine", [ENGINE_CASCADE, ENGINE_OPENAI_REALTIME])
def test_both_engines_keep_cartesia_by_default(engine):
    built = engine_for(Settings(voice_engine=engine, openai_api_key="sk-test"), voice_id="v-1")
    assert isinstance(built.tts, CartesiaTTSService)
    assert built.tts_provider == TTS_PROVIDER_CARTESIA


def test_the_elevenlabs_model_comes_from_the_settings():
    built = engine_for(elevenlabs_settings(elevenlabs_model="eleven_turbo_v2_5"))
    assert built.tts._settings.model == "eleven_turbo_v2_5"


@pytest.mark.parametrize("language", ["es", "es-MX", "es-CO"])
def test_the_agent_language_reaches_elevenlabs_as_a_code_it_accepts(language):
    built = engine_for(elevenlabs_settings(), language=language)
    assert built.tts._settings.language == "es"


def test_a_cartesia_voice_id_from_the_agent_is_ignored_with_elevenlabs():
    built = engine_for(elevenlabs_settings(), voice_id=CARTESIA_VOICE)
    assert built.tts._settings.voice == ELEVENLABS_VOICE


def test_an_elevenlabs_voice_id_from_the_agent_is_used():
    built = engine_for(elevenlabs_settings(), voice_id=OTHER_ELEVENLABS_VOICE)
    assert built.tts._settings.voice == OTHER_ELEVENLABS_VOICE


@pytest.mark.parametrize(
    "voice,expected",
    [
        (ELEVENLABS_VOICE, True),
        (OTHER_ELEVENLABS_VOICE, True),
        (CARTESIA_VOICE, False),
        ("21m00Tcm4TlvDq8ikWA", False),
        ("21m00Tcm4TlvDq8ikWAM1", False),
        ("21m00Tcm4-lvDq8ikWAM", False),
        ("", False),
        (None, False),
    ],
)
def test_elevenlabs_voice_ids_are_recognized(voice, expected):
    assert is_elevenlabs_voice(voice) is expected


# ------------------------------------------------------------- voice failure


def elevenlabs_error(tts, error: str, category: ErrorCategory | None = None) -> ErrorFrame:
    frame = ErrorFrame(error=error, category=category)
    frame.processor = tts
    return frame


@pytest.mark.parametrize(
    "error",
    [
        "ElevenLabsTTSService#0 connection closed, but with an error: "
        "received 1008 (policy violation) quota_exceeded; then sent 1008 (policy violation)",
        "received 1008 (policy violation) This request exceeds your quota of 10000. "
        "You have 3 credits remaining, while 20 credits are required for this request.",
    ],
    ids=["reason-code", "reason-message"],
)
def test_an_elevenlabs_quota_close_ends_the_call_as_quota_exceeded(error):
    tts = engine_for(elevenlabs_settings()).tts
    failure = classify_tts_error(elevenlabs_error(tts, error), tts, TTS_PROVIDER_ELEVENLABS)
    assert failure is not None
    assert failure.reason == TTS_QUOTA_EXCEEDED
    assert failure.detail.startswith("elevenlabs: ")


@pytest.mark.parametrize(
    "error,category",
    [
        ("Unknown error occurred: server rejected WebSocket connection: HTTP 401", None),
        ("Unknown error occurred: invalid key", ErrorCategory.AUTHENTICATION),
        ("received 1008 (policy violation) invalid_api_key; then sent 1008", None),
        ("received 1008 (policy violation) Invalid API key; then sent 1008", None),
    ],
    ids=["http-401", "category", "reason-code", "reason-message"],
)
def test_rejected_elevenlabs_credentials_end_the_call(error, category):
    tts = engine_for(elevenlabs_settings()).tts
    failure = classify_tts_error(elevenlabs_error(tts, error, category), tts, "elevenlabs")
    assert failure is not None
    assert failure.reason == TTS_FAILED


# --------------------------------------------------------------------- usage


def test_usage_names_the_tts_provider():
    assert CallUsage().to_payload()["tts_provider"] == TTS_PROVIDER_CARTESIA
    payload = CallUsage(tts_provider=TTS_PROVIDER_ELEVENLABS).to_payload()
    assert payload["tts_provider"] == "elevenlabs"


def test_a_call_reports_its_tts_characters_under_the_selected_provider():
    class Connection:
        pc_id = "pc"

    call = VoiceCall(
        settings=elevenlabs_settings(),
        api=None,
        agent=AgentConfig(id=1, name="Sofía"),
        connection=Connection(),
        call_uuid="u-1",
    )
    assert call.usage.to_payload()["tts_provider"] == TTS_PROVIDER_ELEVENLABS
    assert call._tts_provider == TTS_PROVIDER_ELEVENLABS
