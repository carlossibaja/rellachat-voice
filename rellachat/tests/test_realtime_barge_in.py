"""OpenAI Realtime barge-in: noise must not cut the agent off, real speech still does (no network)."""

import asyncio
import json

import pytest
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.services.openai.realtime import events

from rellachat.config import ENGINE_OPENAI_REALTIME, Settings
from rellachat.engine import INTERRUPT_MIN_WORDS, build_engine
from rellachat.realtime_turns import (
    BargeInRealtimeLLMService,
    could_become_hallucination,
    is_noise_hallucination,
)
from rellachat.usage import CallUsage


def realtime_llm() -> BargeInRealtimeLLMService:
    settings = Settings(
        voice_engine=ENGINE_OPENAI_REALTIME,
        openai_api_key="sk-test",
        cartesia_api_key="ck-test",
        cartesia_voice_id="voice-default",
    )
    engine = build_engine(
        settings,
        system_prompt="Eres Sofía.",
        language_code="es",
        voice_id=None,
        usage=CallUsage(),
        label="test",
    )
    return engine.llm


class Recorder:
    """Captures what the service broadcasts, pushes and sends to OpenAI."""

    def __init__(self, llm: BargeInRealtimeLLMService):
        self.broadcasts: list[type] = []
        self.pushed: list = []
        self.sent: list = []
        self.responses = 0

        async def broadcast_frame(frame_cls, **kwargs):
            self.broadcasts.append(frame_cls)

        async def push_frame(frame, direction=None):
            self.pushed.append(frame)

        async def send_client_event(event):
            self.sent.append(event)

        async def create_response():
            self.responses += 1
            llm._response_active = True

        async def noop():
            return None

        llm.broadcast_frame = broadcast_frame
        llm.push_frame = push_frame
        llm.send_client_event = send_client_event
        llm._create_response = create_response
        llm.start_ttfb_metrics = noop
        llm.start_processing_metrics = noop

    @property
    def transcripts(self) -> list[str]:
        return [f.text for f in self.pushed if type(f) is TranscriptionFrame]

    @property
    def deleted(self) -> list[str]:
        return [e.item_id for e in self.sent if isinstance(e, events.ConversationItemDeleteEvent)]


def evt(type_: str, item_id: str = "item-1", **fields):
    data = {"type": type_, "event_id": "evt", "item_id": item_id, **fields}
    if type_.startswith("conversation.item.input_audio_transcription"):
        data.setdefault("content_index", 0)
    if type_.startswith("input_audio_buffer.speech"):
        data.setdefault("audio_start_ms", 0)
        data.setdefault("audio_end_ms", 0)
    return events.parse_server_event(json.dumps(data))


def started(item_id="item-1"):
    return evt("input_audio_buffer.speech_started", item_id)


def stopped(item_id="item-1"):
    return evt("input_audio_buffer.speech_stopped", item_id)


def delta(text, item_id="item-1"):
    return evt("conversation.item.input_audio_transcription.delta", item_id, delta=text)


def completed(text, item_id="item-1"):
    return evt("conversation.item.input_audio_transcription.completed", item_id, transcript=text)


# ------------------------------------------------------------------ configuration


def test_the_realtime_engine_interrupts_the_agent_only_with_real_speech():
    llm = realtime_llm()
    assert isinstance(llm, BargeInRealtimeLLMService)
    assert llm.interrupt_min_words == INTERRUPT_MIN_WORDS == 2
    detection = llm._settings.session_properties.audio.input.turn_detection
    # OpenAI must not cancel the reply on raw speech, nor answer noise on its own:
    # the service decides both from what the caller actually said.
    assert detection.interrupt_response is False
    assert detection.create_response is False


# ------------------------------------------------------------------ hallucinations


@pytest.mark.parametrize(
    "text",
    [
        "Chao.",
        "¡Gracias!",
        "Gracias por ver el video.",
        "Subtítulos realizados por la comunidad de Amara.org",
        "",
        " ... ",
    ],
)
def test_typical_whisper_noise_hallucinations_are_recognized(text):
    assert is_noise_hallucination(text)


@pytest.mark.parametrize("text", ["Chao, que esté bien", "sí, espera", "gracias, eso era todo"])
def test_real_phrases_are_not_hallucinations(text):
    assert not is_noise_hallucination(text)


def test_a_partial_transcript_that_may_still_become_a_hallucination_is_held():
    assert could_become_hallucination("Gracias por")
    assert not could_become_hallucination("Gracias, espera")


# ------------------------------------------------------------------ barge-in


def test_when_the_agent_is_quiet_speech_starts_the_turn_at_once_and_gets_an_answer():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        await llm._handle_evt_speech_started(started())
        assert rec.broadcasts == [ProposedUserStartedSpeakingFrame]
        await llm._handle_evt_speech_stopped(stopped())
        assert rec.broadcasts[-1] is ProposedUserStoppedSpeakingFrame
        await llm.handle_evt_input_audio_transcription_completed(completed("sí"))
        assert rec.transcripts == ["sí"]
        # The local turn stop asks OpenAI for the reply
        await llm._handle_user_stopped_speaking(None)
        assert rec.responses == 1

    asyncio.run(scenario())


def test_noise_while_the_agent_speaks_does_not_cut_it_off_and_is_dropped():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._bot_speaking = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_input_audio_transcription_delta(delta("Chao"))
        await llm._handle_evt_speech_stopped(stopped())
        await llm.handle_evt_input_audio_transcription_completed(completed("Chao."))
        assert rec.broadcasts == []
        assert rec.transcripts == []
        assert rec.deleted == ["item-1"]
        assert rec.responses == 0

    asyncio.run(scenario())


def test_two_words_while_the_agent_speaks_interrupt_it_before_the_caller_finishes():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._bot_speaking = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_input_audio_transcription_delta(delta("Sí,"))
        assert rec.broadcasts == []
        await llm._handle_evt_input_audio_transcription_delta(delta(" espera"))
        assert rec.broadcasts == [ProposedUserStartedSpeakingFrame]
        assert any(isinstance(f, InterimTranscriptionFrame) for f in rec.pushed)
        await llm._handle_evt_speech_stopped(stopped())
        await llm.handle_evt_input_audio_transcription_completed(completed("Sí, espera."))
        assert rec.broadcasts == [
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
        ]
        assert rec.transcripts == ["Sí, espera."]
        assert rec.deleted == []

    asyncio.run(scenario())


def test_real_speech_over_the_agent_counts_once_its_transcript_arrives():
    # No interim words during the speech: the final transcript decides
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._bot_speaking = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_speech_stopped(stopped())
        assert rec.broadcasts == []
        await llm.handle_evt_input_audio_transcription_completed(completed("No, espera un momento"))
        assert rec.broadcasts == [
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
        ]
        assert rec.transcripts == ["No, espera un momento"]

    asyncio.run(scenario())


def test_a_hallucinated_phrase_over_the_agent_is_dropped_even_with_several_words():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._bot_speaking = True
        await llm._handle_evt_speech_started(started())
        for word in ("Gracias", " por", " ver", " el", " video."):
            await llm._handle_evt_input_audio_transcription_delta(delta(word))
        await llm._handle_evt_speech_stopped(stopped())
        await llm.handle_evt_input_audio_transcription_completed(
            completed("Gracias por ver el video.")
        )
        assert rec.broadcasts == []
        assert rec.transcripts == []
        assert rec.deleted == ["item-1"]

    asyncio.run(scenario())


def test_a_one_word_answer_counts_when_the_agent_finished_before_the_caller():
    # "sí" said over the last syllables of a question: the agent is quiet when it ends
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._bot_speaking = True
        await llm._handle_evt_speech_started(started())
        llm._bot_speaking = False
        await llm._handle_evt_speech_stopped(stopped())
        await llm.handle_evt_input_audio_transcription_completed(completed("Sí."))
        assert rec.broadcasts == [
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
        ]
        assert rec.transcripts == ["Sí."]

    asyncio.run(scenario())


def test_a_real_interruption_cancels_the_reply_openai_is_still_writing():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._response_active = True
        await llm._handle_interruption()
        assert any(isinstance(e, events.ResponseCancelEvent) for e in rec.sent)

    asyncio.run(scenario())


def test_a_turn_that_ends_while_a_reply_runs_is_answered_once_that_reply_is_done():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._response_active = True
        await llm._handle_user_stopped_speaking(None)
        assert rec.responses == 0
        done = events.parse_server_event(
            json.dumps(
                {
                    "type": "response.done",
                    "event_id": "evt",
                    "response": {"id": "r1", "status": "cancelled", "output": []},
                }
            )
        )
        await llm._handle_evt_response_done(done)
        assert rec.responses == 1

    asyncio.run(scenario())


# ------------------------------------------------------------------ one reply per turn


def response_done(status="completed"):
    return events.parse_server_event(
        json.dumps(
            {
                "type": "response.done",
                "event_id": "evt",
                "response": {"id": "r1", "status": status, "output": []},
            }
        )
    )


def test_aló_while_the_opening_reply_is_being_written_does_not_restart_it():
    # Outbound: "Aló" arrives while OpenAI still writes the opener, before any audio. It used to
    # start a turn at once, cancel the opener and ask for a new one: a fragment, then the opener.
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._response_active = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_speech_stopped(stopped())
        await llm.handle_evt_input_audio_transcription_completed(completed("Aló."))
        assert rec.broadcasts == []
        assert not any(isinstance(e, events.ResponseCancelEvent) for e in rec.sent)
        assert rec.deleted == ["item-1"]
        assert rec.responses == 0

    asyncio.run(scenario())


def test_real_words_over_the_opening_reply_still_interrupt_it():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._response_active = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_input_audio_transcription_delta(delta("¿Quién"))
        await llm._handle_evt_input_audio_transcription_delta(delta(" habla?"))
        assert rec.broadcasts == [ProposedUserStartedSpeakingFrame]

    asyncio.run(scenario())


def test_after_the_agent_spoke_once_quiet_speech_starts_the_turn_at_once():
    # A reply still being written later in the call does not hold the caller's speech
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._agent_spoke = True
        llm._response_active = True
        await llm._handle_evt_speech_started(started())
        assert rec.broadcasts == [ProposedUserStartedSpeakingFrame]

    asyncio.run(scenario())


def test_a_turn_already_taken_in_by_the_running_reply_is_not_answered_twice():
    # A reply OpenAI created after the caller's speech was committed (e.g. the one owed to a
    # tool result) already hears the caller: the turn must not get a second reply after it.
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._agent_spoke = True
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_speech_stopped(stopped())
        # That reply starts before the local turn stop gets here
        await llm._handle_evt_response_created(response_created())
        await llm._handle_user_stopped_speaking(None)
        await llm._handle_evt_response_done(response_done())
        assert rec.responses == 0

    asyncio.run(scenario())


def test_a_turn_that_ends_after_the_running_reply_started_is_still_answered():
    async def scenario():
        llm = realtime_llm()
        rec = Recorder(llm)
        llm._agent_spoke = True
        await llm._handle_evt_response_created(response_created())
        await llm._handle_evt_speech_started(started())
        await llm._handle_evt_speech_stopped(stopped())
        await llm._handle_user_stopped_speaking(None)
        await llm._handle_evt_response_done(response_done())
        assert rec.responses == 1

    asyncio.run(scenario())


# ------------------------------------------------------------------ text before a tool


def function_call_events(name: str, call_id: str = "call-1"):
    added = events.parse_server_event(
        json.dumps(
            {
                "type": "conversation.item.added",
                "event_id": "evt",
                "item": {
                    "id": "fc-1",
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                },
            }
        )
    )
    done = events.parse_server_event(
        json.dumps(
            {
                "type": "response.function_call_arguments.done",
                "event_id": "evt",
                "response_id": "r1",
                "item_id": "fc-1",
                "output_index": 1,
                "call_id": call_id,
                "arguments": "{}",
            }
        )
    )
    return added, done


def text_delta(text: str):
    return events.parse_server_event(
        json.dumps(
            {
                "type": "response.output_text.delta",
                "event_id": "evt",
                "response_id": "r1",
                "item_id": "msg-1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            }
        )
    )


def response_created():
    return events.parse_server_event(
        json.dumps(
            {
                "type": "response.created",
                "event_id": "evt",
                "response": {"id": "r1", "status": "in_progress", "output": []},
            }
        )
    )


async def model_writes_then_calls(llm, text: str, tool: str, call_id: str = "call-1"):
    ran = []

    async def run_function_calls(calls):
        ran.extend(c.function_name for c in calls)

    llm.run_function_calls = run_function_calls
    await llm._handle_evt_response_created(response_created())
    for word in text.split(" "):
        await llm._handle_evt_text_delta(text_delta(word + " "))
    added, done = function_call_events(tool, call_id)
    await llm._handle_evt_conversation_item_added(added)
    await llm._handle_evt_function_call_arguments_done(done)
    return ran


def test_narration_before_a_lookup_is_never_spoken():
    async def scenario():
        llm = realtime_llm()
        Recorder(llm)
        ran = await model_writes_then_calls(
            llm,
            "Perfecto, déjame revisar horarios disponibles y ahora te propongo dos opciones.",
            "consultar_disponibilidad",
        )
        assert ran == ["consultar_disponibilidad"]
        gate = llm.spoken_text_gate
        assert gate.should_drop(
            "Perfecto, déjame revisar horarios disponibles y ahora te propongo dos opciones."
        )

    asyncio.run(scenario())


def test_only_the_unspoken_last_sentence_is_dropped():
    # "Perfecto." already went to the voice when "¿Prefieres" began; the rest is held by it
    async def scenario():
        llm = realtime_llm()
        Recorder(llm)
        await model_writes_then_calls(
            llm, "Perfecto. Déjame confirmar el horario exacto de mañana.", "agendar_cita"
        )
        gate = llm.spoken_text_gate
        assert not gate.should_drop("Perfecto.")
        assert gate.should_drop("Déjame confirmar el horario exacto de mañana.")

    asyncio.run(scenario())


def test_a_question_before_a_silent_tool_is_spoken_and_waits_for_the_caller():
    async def scenario():
        llm = realtime_llm()
        Recorder(llm)
        await model_writes_then_calls(
            llm, "Perfecto. ¿Prefieres una demo o la implementación?", "crear_lead"
        )
        assert not llm.spoken_text_gate.should_drop("¿Prefieres una demo o la implementación?")
        assert llm.asked_caller_before_call("call-1")
        # Asked once
        assert not llm.asked_caller_before_call("call-1")

    asyncio.run(scenario())


def test_a_goodbye_before_ending_the_call_is_spoken():
    async def scenario():
        llm = realtime_llm()
        Recorder(llm)
        await model_writes_then_calls(llm, "Gracias por tu tiempo, que estés muy bien.", "end_call")
        assert not llm.spoken_text_gate.should_drop("Gracias por tu tiempo, que estés muy bien.")
        assert not llm.asked_caller_before_call("call-1")

    asyncio.run(scenario())


def test_an_interruption_forgets_the_text_to_drop():
    async def scenario():
        llm = realtime_llm()
        Recorder(llm)
        await model_writes_then_calls(llm, "Déjame pensar cómo encajar la demo.", "crear_lead")
        await llm._handle_interruption()
        assert not llm.spoken_text_gate.should_drop("Déjame pensar cómo encajar la demo.")

    asyncio.run(scenario())
