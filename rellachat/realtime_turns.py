"""Barge-in for the OpenAI Realtime engine: noise must not cut the agent off.

OpenAI's server VAD reports every sound as speech: on a call with a fan running, each burst of
noise started a caller turn, which cut the agent off mid-sentence, and Whisper transcribed the
noise as words nobody said ("Chao"), which the model then answered.

The cascade engine already requires ``INTERRUPT_MIN_WORDS`` transcribed words before the caller
cuts the agent off. :class:`BargeInRealtimeLLMService` does the same for OpenAI Realtime:

* While the agent is quiet, speech starts the caller's turn at once, as before.
* While the agent speaks, speech is held: it starts the turn (and interrupts the agent) only
  once its streaming transcript reaches the minimum words and cannot still turn into a typical
  Whisper hallucination. When the caller stops before that, the final transcript decides; one
  word is enough then if the agent already finished speaking.
* Held speech that never qualifies is noise: its turn never starts, its transcript is dropped and
  its item is deleted from OpenAI's conversation, so the model never answers it.

For that the session turns off OpenAI's own ``interrupt_response`` and ``create_response``: this
service cancels the reply on a real interruption and asks for the answer when the caller's turn
ends (``UserStoppedSpeakingFrame``).

The opening reply counts as the agent speaking from the moment it is asked for: an outbound
caller's "Aló" while OpenAI still writes the opener no longer cancels it and asks for it again
(the caller heard a fragment, then the whole opener).

Each caller turn gets one reply: a turn the running reply already heard (OpenAI created it after
the caller's speech was committed) is not answered again once that reply is done.

Text the model writes in the same reply as a tool call, before it, is mostly narration ("déjame
revisar horarios"), and the reply after the tool's result speaks on top of it. The voice skips it
(:class:`~rellachat.spoken_text.SpokenTextGate`), except before ``end_call`` and the transfer, and
except a question before a silent tool: that one is said, and the caller answers it before the
model speaks again (see ``asked_caller_before_call``). The TTS only speaks a reply's last sentence
once the reply is done, which is after the tool call, so that sentence is never heard; sentences
before it were already spoken.

Tradeoff: a hallucination phrase is only dropped when it started while the agent was speaking. A
real "chao" said over the agent is dropped too; said while the agent is quiet it is answered.
"""

import re
import unicodedata
from dataclasses import dataclass

from loguru import logger
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, Frame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.transcriptions.language import Language
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

from rellachat.spoken_text import SpokenTextGate

# What Whisper writes for noise or silence in Spanish (and English) calls, normalized
# (lowercase, no accents, no punctuation). Exact phrases only: anything else counts as speech.
NOISE_HALLUCINATIONS = frozenset(
    {
        "chao",
        "chau",
        "adios",
        "gracias",
        "muchas gracias",
        "gracias por ver",
        "gracias por ver el video",
        "gracias por ver este video",
        "gracias por su atencion",
        "suscribete",
        "suscribete al canal",
        "subtitulos",
        "subtitulos realizados por la comunidad de amara org",
        "subtitulos por la comunidad de amara org",
        "subtitulado por la comunidad de amara org",
        "bye",
        "thank you",
        "thanks for watching",
        "thank you for watching",
    }
)


def normalize_transcript(text: str) -> str:
    """Lowercase words without accents or punctuation, single-spaced."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", plain).split())


def transcript_words(text: str) -> int:
    """Words in a transcript, punctuation-only tokens not counted."""
    return len(normalize_transcript(text).split())


def is_noise_hallucination(text: str) -> bool:
    """Whether ``text`` is empty or one of Whisper's typical noise hallucinations."""
    normalized = normalize_transcript(text)
    return not normalized or normalized in NOISE_HALLUCINATIONS


def could_become_hallucination(text: str) -> bool:
    """Whether a partial transcript may still end as a noise hallucination."""
    normalized = normalize_transcript(text)
    return any(
        phrase == normalized or phrase.startswith(normalized + " ")
        for phrase in NOISE_HALLUCINATIONS
    )


@dataclass
class _HeldSpeech:
    """Caller speech that started while the agent was speaking, not yet a turn."""

    text: str = ""
    # Whether its streaming transcript already started the caller's turn
    confirmed: bool = False
    # Whether OpenAI reported the speech over, and if the agent was still speaking then
    stopped: bool = False
    agent_spoke_through: bool = True
    # Speech commits counted when OpenAI reported it over (see ``_speech_commits``)
    commit: int = 0


class BargeInRealtimeLLMService(OpenAIRealtimeLLMService):
    """OpenAI Realtime that lets the caller interrupt the agent only with real speech.

    Requires server turn detection with ``interrupt_response`` and ``create_response`` off (see
    ``rellachat.engine.realtime_session_properties``). With turn detection disabled it behaves
    exactly like ``OpenAIRealtimeLLMService``.
    """

    def __init__(
        self,
        *,
        interrupt_min_words: int,
        hold_tools: frozenset[str] | set[str] = frozenset(),
        speaking_tools: frozenset[str] | set[str] = frozenset({"end_call", "transfer_to_advisor"}),
        spoken_text_gate: SpokenTextGate | None = None,
        language: Language | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            interrupt_min_words: Words the caller must say to cut the agent off.
            hold_tools: Tools the call covers with a hold phrase: text before them is never said.
            speaking_tools: Tools whose preceding text is always said (a goodbye before
                ``end_call``).
            spoken_text_gate: Where the text the voice must skip goes; shared with the TTS.
            language: The agent's language, to cut the reply into sentences like the TTS does.
            **kwargs: Arguments for ``OpenAIRealtimeLLMService``.
        """
        super().__init__(**kwargs)
        self._interrupt_min_words = interrupt_min_words
        self._hold_tools = frozenset(hold_tools)
        self._speaking_tools = frozenset(speaking_tools)
        self.spoken_text_gate = spoken_text_gate or SpokenTextGate()
        self._language = language
        self._bot_speaking = False
        # Whether the agent has been heard at all in this call (the opener started)
        self._agent_spoke = False
        self._held: dict[str, _HeldSpeech] = {}
        # A caller turn ended while a reply was running: answer it once that reply is done
        self._caller_answer_owed = False
        # Caller speech OpenAI committed so far, the latest one that is a turn, and how many
        # the running reply heard: a reply hears every commit reported before it was created.
        self._speech_commits = 0
        self._turn_commit = 0
        self._reply_heard_commits = -1
        # The running reply's text, and the part of it the TTS has not spoken yet
        self._reply_text = ""
        self._unspoken = self._sentence_splitter()
        # Tool calls whose reply asked the caller a question first
        self._calls_after_question: set[str] = set()

    @property
    def interrupt_min_words(self) -> int:
        """Words the caller must say to cut the agent off."""
        return self._interrupt_min_words

    def _barge_in_active(self) -> bool:
        return not self._is_turn_detection_disabled()

    def _agent_busy(self) -> bool:
        """Whether the agent speaks, or its opening reply is being written."""
        return self._bot_speaking or (self._response_active and not self._agent_spoke)

    def _sentence_splitter(self) -> SimpleTextAggregator:
        splitter = SimpleTextAggregator()
        if self._language is not None:
            splitter.set_language(self._language)
        return splitter

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Track whether the agent is speaking, then process the frame as usual."""
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._agent_spoke = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        await super().process_frame(frame, direction)

    # ------------------------------------------------------------------ caller speech

    async def _handle_evt_speech_started(self, evt):
        if not self._barge_in_active() or not self._agent_busy():
            self._caller_answer_owed = False
            await super()._handle_evt_speech_started(evt)
            return
        logger.debug(f"{self}: caller speech over the agent held until it is words ({evt.item_id})")
        self._held[evt.item_id] = _HeldSpeech()

    async def _handle_evt_input_audio_transcription_delta(self, evt):
        await super()._handle_evt_input_audio_transcription_delta(evt)
        held = self._held.get(evt.item_id)
        if held is None or held.confirmed or held.stopped:
            return
        held.text += evt.delta
        if transcript_words(held.text) >= self._interrupt_min_words and not (
            could_become_hallucination(held.text)
        ):
            held.confirmed = True
            logger.debug(f"{self}: caller interrupts the agent: {held.text!r}")
            await self._start_caller_turn(evt)

    async def _handle_evt_speech_stopped(self, evt):
        self._speech_commits += 1
        held = self._held.get(evt.item_id)
        if held is None or held.confirmed:
            self._held.pop(evt.item_id, None)
            await self._end_caller_turn(evt, self._speech_commits)
            return
        held.stopped = True
        held.agent_spoke_through = self._agent_busy()
        held.commit = self._speech_commits

    async def handle_evt_input_audio_transcription_completed(self, evt):
        """Pass the caller's transcript on, deciding first whether held speech was words."""
        held = self._held.pop(evt.item_id, None)
        if held is None:
            await super().handle_evt_input_audio_transcription_completed(evt)
            return
        spoke_through = held.agent_spoke_through if held.stopped else self._agent_busy()
        min_words = self._interrupt_min_words if spoke_through else 1
        transcript = evt.transcript or ""
        if transcript_words(transcript) < min_words or is_noise_hallucination(transcript):
            logger.info(f"{self}: dropping noise heard over the agent: {transcript!r}")
            await self.send_client_event(events.ConversationItemDeleteEvent(item_id=evt.item_id))
            return
        await self._start_caller_turn(evt)
        await super().handle_evt_input_audio_transcription_completed(evt)
        if held.stopped:
            await self._end_caller_turn(evt, held.commit)

    async def _start_caller_turn(self, evt):
        self._caller_answer_owed = False
        await super()._handle_evt_speech_started(evt)

    async def _end_caller_turn(self, evt, commit: int):
        self._turn_commit = commit
        await super()._handle_evt_speech_stopped(evt)

    # ------------------------------------------------------------------ replies

    async def _handle_interruption(self):
        # OpenAI no longer cancels the reply on speech: cancel it on a real interruption
        if self._barge_in_active() and self._response_active:
            await self.send_client_event(events.ResponseCancelEvent())
        # The TTS throws away what it had not said; so does the gate
        self.spoken_text_gate.clear()
        self._unspoken = self._sentence_splitter()
        await super()._handle_interruption()

    async def _handle_user_stopped_speaking(self, frame):
        if not self._barge_in_active():
            await super()._handle_user_stopped_speaking(frame)
            return
        if self._response_active:
            # A reply created after this turn's speech was committed already answers it
            if self._reply_heard_commits < self._turn_commit:
                self._caller_answer_owed = True
            return
        await self._create_response()

    async def _create_response(self):
        if self._api_session_ready and not self._response_active:
            # Sent now: OpenAI already has every commit it reported
            self._reply_heard_commits = self._speech_commits
        await super()._create_response()

    async def _handle_evt_response_created(self, evt):
        await super()._handle_evt_response_created(evt)
        self._reply_heard_commits = self._speech_commits
        self._reply_text = ""
        self._unspoken = self._sentence_splitter()

    async def _handle_evt_response_done(self, evt):
        await super()._handle_evt_response_done(evt)
        if not self._caller_answer_owed:
            return
        if self._response_active:
            # A reply owed to tool results started: it takes in the caller's turn too
            self._caller_answer_owed = False
            return
        self._caller_answer_owed = False
        await self._create_response()

    # ------------------------------------------------------------------ text before a tool

    async def _handle_evt_text_delta(self, evt):
        if evt.delta:
            self._reply_text += evt.delta
            # Same cut as the TTS's: what it holds back is what it has not spoken yet
            async for _sentence in self._unspoken.aggregate(evt.delta):
                pass
        await super()._handle_evt_text_delta(evt)

    async def _handle_evt_function_call_arguments_done(self, evt):
        item = self._pending_function_calls.get(evt.call_id)
        if item is not None and item.name not in self._speaking_tools and self._reply_text.strip():
            if item.name not in self._hold_tools and "?" in self._reply_text:
                # The caller was asked something: let them answer before the model speaks again
                self._calls_after_question.add(evt.call_id)
            else:
                unspoken = (await self._unspoken.flush()) or None
                if unspoken is not None and unspoken.text.strip():
                    logger.debug(f"{self}: not saying text before {item.name}: {unspoken.text!r}")
                    self.spoken_text_gate.drop(unspoken.text)
        await super()._handle_evt_function_call_arguments_done(evt)

    def asked_caller_before_call(self, tool_call_id: str) -> bool:
        """Whether the reply that made this call asked the caller a question first (once)."""
        if tool_call_id in self._calls_after_question:
            self._calls_after_question.discard(tool_call_id)
            return True
        return False
