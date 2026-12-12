"""The voice engine of a call: which services hear the caller, think and speak.

``VOICE_ENGINE`` picks one for the whole service:

* ``cascade`` (default): Cartesia STT -> Claude -> Cartesia TTS. Silero VAD and Pipecat's
  turn strategies end the caller's turns.
* ``openai_realtime``: OpenAI Realtime hears the caller's audio and is the brain. Its semantic
  VAD ends the turns and it replies in text only, which Cartesia TTS speaks with the agent's voice.
  OpenAI's own input transcription gives the caller's transcript. No Cartesia STT, no Silero.

``TTS_PROVIDER`` swaps Cartesia TTS for ElevenLabs in either engine (``build_tts``).

``build_engine`` returns the processors that change between engines; ``VoiceCall`` wires them
into the same pipeline and transports for both.
"""

import re
from dataclasses import dataclass, field

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai._constants import OPENAI_REALTIME_WHISPER_MODEL, OPENAI_SAMPLE_RATE
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    InputAudioTranscription,
    SemanticTurnDetection,
    SessionProperties,
)
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from rellachat.config import (
    DEFAULT_OPENAI_REALTIME_EAGERNESS,
    ENGINE_CASCADE,
    ENGINE_OPENAI_REALTIME,
    TTS_PROVIDER_CARTESIA,
    Settings,
)
from rellachat.prompts import HOLD_TOOLS
from rellachat.realtime_turns import BargeInRealtimeLLMService
from rellachat.spoken_text import SpokenTextGate, spoken_text_transform
from rellachat.usage import CallUsage, SttAudioMeter

# Cascade: Cartesia STT works on 16 kHz. OpenAI Realtime takes 24 kHz PCM, so the transports
# resample the caller (WebRTC Opus, Telnyx 8 kHz μ-law) straight to it.
CASCADE_AUDIO_IN_SAMPLE_RATE = 16000
REALTIME_AUDIO_IN_SAMPLE_RATE = OPENAI_SAMPLE_RATE
AUDIO_OUT_SAMPLE_RATE = 24000
# Thinking counts toward this cap: at 200 the model sometimes spent it all thinking and replied with no
# text (the agent went silent). Brevity comes from the prompt's style rules, not from this cap.
LLM_MAX_TOKENS = 400
# Words the caller must say before the agent stops talking: two, so "sí, espera" cuts it off but a single
# word transcribed from background noise (a fan) does not. Interim transcripts count, so it stops fast.
# Both engines: OpenAI Realtime applies it in BargeInRealtimeLLMService.
INTERRUPT_MIN_WORDS = 2
# Unrecognized turns in a row the agent still answers (asks to repeat) before staying quiet
EMPTY_TURN_RECOVERIES = 3
# Silero VAD at Pipecat's defaults: RNNoise already lowers the level of the caller's audio, so a stricter
# min_volume/confidence stopped detecting short answers ("sí") and the turn never ended.
CALLER_VAD_PARAMS = VADParams()

# Transports, for the noise filter: SmallWebRTC (WhatsApp and browser tests) and Telnyx
TRANSPORT_WHATSAPP = "whatsapp"
TRANSPORT_PHONE = "phone"


class EngineConfigError(Exception):
    """Raised when the selected engine is missing what it needs (e.g. its API key)."""


@dataclass
class VoiceEngine:
    """The engine-specific part of a call's pipeline.

    The pipeline is ``input -> gate -> *before_user_aggregator -> user aggregator -> llm -> tts
    -> injector -> output -> assistant aggregator``.
    """

    name: str
    llm: LLMService
    tts: TTSService
    audio_in_sample_rate: int
    # Who speaks (TTS_PROVIDER), for logs and the reason a call ends when the voice stops working
    tts_provider: str = TTS_PROVIDER_CARTESIA
    # Processors between the caller gate and the user aggregator (the cascade's STT)
    before_user_aggregator: list[FrameProcessor] = field(default_factory=list)
    # None: Pipecat's defaults, which a realtime LLM configures itself (external turn strategies)
    user_params: LLMUserAggregatorParams | None = None

    @property
    def realtime(self) -> bool:
        return self.name == ENGINE_OPENAI_REALTIME


def to_language(code: str | None) -> Language:
    """Map an agent language code (``es``, ``es-MX``) to a pipecat Language."""
    value = (code or "es").strip()
    for candidate in (value, value.split("-")[0].lower()):
        try:
            return Language(candidate)
        except ValueError:
            continue
    return Language.ES


def iso_language(code: str | None) -> str:
    """ISO-639-1 code (``es``) for OpenAI's input transcription."""
    return str(to_language(code).value).split("-")[0].lower()


def noise_filter_applies(settings: Settings, transport: str) -> bool:
    """Whether the caller's audio on ``transport`` goes through RNNoise.

    OpenAI Realtime never gets it on phone calls: Telnyx audio is narrowband, and RNNoise lowers
    the caller's level there, which the semantic VAD hears as quieter speech.
    """
    if settings.uses_openai_realtime and transport == TRANSPORT_PHONE:
        return False
    if settings.noise_filter == "off":
        return False
    if settings.noise_filter == "whatsapp":
        return transport == TRANSPORT_WHATSAPP
    return True


# An ElevenLabs voice id: 20 letters and digits (``21m00Tcm4TlvDq8ikWAM``). Cartesia voice ids
# are UUIDs (36 characters with dashes), so the two can never be mistaken for each other.
ELEVENLABS_VOICE_PATTERN = re.compile(r"^[A-Za-z0-9]{20}$")
# Agent voice ids already logged as ignored under ElevenLabs, so each is logged once
_ignored_voice_ids: set[str] = set()


def is_elevenlabs_voice(voice_id: str | None) -> bool:
    """Whether ``voice_id`` has the shape of an ElevenLabs voice id."""
    return bool(voice_id) and ELEVENLABS_VOICE_PATTERN.match(voice_id) is not None


def elevenlabs_voice(settings: Settings, voice_id: str | None) -> str:
    """The agent's voice when it is an ElevenLabs id, else ``ELEVENLABS_VOICE_ID``.

    Agents carry a Cartesia voice id from the API; ElevenLabs cannot speak with it.
    """
    if is_elevenlabs_voice(voice_id):
        return voice_id
    if voice_id and voice_id not in _ignored_voice_ids:
        _ignored_voice_ids.add(voice_id)
        logger.info(
            f"TTS_PROVIDER=elevenlabs: ignoring the agent's voice {voice_id!r} "
            f"(not an ElevenLabs voice id); using {settings.elevenlabs_voice_id}"
        )
    return settings.elevenlabs_voice_id


def build_tts(
    settings: Settings,
    voice_id: str | None,
    language: Language,
    gate: SpokenTextGate | None = None,
) -> TTSService:
    """The agent's voice in both engines, from ``TTS_PROVIDER``: Cartesia or ElevenLabs.

    Either one takes the output sample rate from the pipeline (``AUDIO_OUT_SAMPLE_RATE``). What
    it says goes through ``spoken_text_transform``: times in words, and text in ``gate`` skipped.
    """
    tts: TTSService
    if settings.uses_elevenlabs_tts:
        # The streaming (websocket) service: audio starts while the reply is still being written
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

        tts = ElevenLabsTTSService(
            api_key=settings.elevenlabs_api_key,
            settings=ElevenLabsTTSService.Settings(
                voice=elevenlabs_voice(settings, voice_id),
                model=settings.elevenlabs_model,
                language=language,
            ),
        )
    else:
        tts = CartesiaTTSService(
            api_key=settings.cartesia_api_key,
            settings=CartesiaTTSService.Settings(
                voice=voice_id or settings.cartesia_voice_id,
                language=language,
            ),
        )
    tts.add_text_transformer(spoken_text_transform(gate))
    return tts


def build_cascade(
    settings: Settings,
    *,
    system_prompt: str,
    language: Language,
    voice_id: str | None,
    usage: CallUsage,
    label: str,
) -> VoiceEngine:
    """Cartesia STT -> Claude -> Cartesia TTS, with Silero VAD ending the caller's turns."""
    stt = CartesiaSTTService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaSTTService.Settings(
            language=language,
            **({"model": settings.cartesia_stt_model} if settings.cartesia_stt_model else {}),
        ),
    )
    llm = AnthropicLLMService(
        api_key=settings.anthropic_api_key,
        settings=AnthropicLLMService.Settings(
            model=settings.anthropic_model,
            system_instruction=system_prompt,
            max_tokens=LLM_MAX_TOKENS,
        ),
    )
    user_params = LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=CALLER_VAD_PARAMS),
        # Phone audio carries noise and echo: only transcribed words start a turn, and
        # cutting the agent off mid-sentence takes INTERRUPT_MIN_WORDS.
        user_turn_strategies=UserTurnStrategies(
            start=[MinWordsUserTurnStartStrategy(min_words=INTERRUPT_MIN_WORDS)]
        ),
        # Never go silent after a few unrecognized turns: keep asking the caller to repeat
        empty_user_turn=EmptyUserTurnConfig(max_consecutive_recoveries=EMPTY_TURN_RECOVERIES),
    )
    return VoiceEngine(
        name=ENGINE_CASCADE,
        llm=llm,
        tts=build_tts(settings, voice_id, language),
        tts_provider=settings.tts_provider,
        audio_in_sample_rate=CASCADE_AUDIO_IN_SAMPLE_RATE,
        before_user_aggregator=[
            SttAudioMeter(usage.add_input_audio, name=f"stt-meter-{label}"),
            stt,
        ],
        user_params=user_params,
    )


def realtime_session_properties(
    language: Language, eagerness: str = DEFAULT_OPENAI_REALTIME_EAGERNESS
) -> SessionProperties:
    """Text-only replies, semantic VAD for the end of turn, and the caller's transcript.

    OpenAI neither cancels the reply on speech nor answers on its own: noise would cut the agent
    off and get answered. ``BargeInRealtimeLLMService`` does both once the speech is words.
    """
    return SessionProperties(
        audio=AudioConfiguration(
            input=AudioInput(
                transcription=InputAudioTranscription(
                    model=OPENAI_REALTIME_WHISPER_MODEL,
                    language=iso_language(language.value),
                ),
                turn_detection=SemanticTurnDetection(
                    eagerness=eagerness, create_response=False, interrupt_response=False
                ),
            )
        ),
        # Cartesia speaks: OpenAI never produces audio
        output_modalities=["text"],
    )


def build_openai_realtime(
    settings: Settings, *, system_prompt: str, language: Language, voice_id: str | None
) -> VoiceEngine:
    """OpenAI Realtime hears the caller and writes the reply; Cartesia TTS speaks it."""
    if not settings.openai_api_key:
        raise EngineConfigError("VOICE_ENGINE=openai_realtime needs OPENAI_API_KEY")
    # Text the model writes before a tool call: the service decides, the voice skips it
    gate = SpokenTextGate()
    llm = BargeInRealtimeLLMService(
        interrupt_min_words=INTERRUPT_MIN_WORDS,
        hold_tools=HOLD_TOOLS,
        spoken_text_gate=gate,
        language=language,
        api_key=settings.openai_api_key,
        settings=BargeInRealtimeLLMService.Settings(
            model=settings.openai_realtime_model,
            system_instruction=system_prompt,
            session_properties=realtime_session_properties(
                language, settings.openai_realtime_eagerness
            ),
        ),
    )
    return VoiceEngine(
        name=ENGINE_OPENAI_REALTIME,
        llm=llm,
        tts=build_tts(settings, voice_id, language, gate),
        tts_provider=settings.tts_provider,
        audio_in_sample_rate=REALTIME_AUDIO_IN_SAMPLE_RATE,
    )


def build_engine(
    settings: Settings,
    *,
    system_prompt: str,
    language_code: str | None,
    voice_id: str | None,
    usage: CallUsage,
    label: str,
) -> VoiceEngine:
    """The engine ``settings.voice_engine`` selects, built for one call."""
    language = to_language(language_code)
    if settings.uses_openai_realtime:
        return build_openai_realtime(
            settings, system_prompt=system_prompt, language=language, voice_id=voice_id
        )
    return build_cascade(
        settings,
        system_prompt=system_prompt,
        language=language,
        voice_id=voice_id,
        usage=usage,
        label=label,
    )
