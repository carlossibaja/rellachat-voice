"""What the agent's voice says: times in words, and text the model wrote before a tool unsaid."""

import asyncio

import pytest
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

from rellachat.config import ENGINE_OPENAI_REALTIME, Settings
from rellachat.engine import build_engine
from rellachat.spoken_text import SpokenTextGate, say_times, spoken_text_transform
from rellachat.usage import CallUsage


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("a las 10:00 a. m.", "a las diez de la mañana"),
        ("a las 11:00 a.m.", "a las once de la mañana"),
        ("para las 3:30 p. m.", "para las tres y media de la tarde"),
        ("a las 15:00", "a las tres de la tarde"),
        ("a las 10 a. m. y listo", "a las diez de la mañana y listo"),
        ("a las 12:00 p. m.", "a las doce del mediodía"),
        ("a las 12 a. m.", "a las doce de la noche"),
        ("a las 0:00", "a las doce de la noche"),
        ("a la 1:00 p. m.", "a la una de la tarde"),
        ("a las 1:15 PM", "a la una y cuarto de la tarde"),
        ("a las 9:45 a. m.", "a las nueve y cuarenta y cinco de la mañana"),
        ("a las 8:20 p. m.", "a las ocho y veinte de la noche"),
        ("a las 5:05 a. m.", "a las cinco y cinco de la madrugada"),
        ("a las 9:00", "a las nueve"),
        ("hoy 10:00 a. m. o 4 pm", "hoy las diez de la mañana o las cuatro de la tarde"),
        (
            "Te propongo dos opciones: hoy sábado a las 11:00 a. m.",
            "Te propongo dos opciones: hoy sábado a las once de la mañana",
        ),
    ],
)
def test_times_are_said_in_words(text, spoken):
    assert say_times(text) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "Somos 10 personas.",
        "Cuesta 120.000 pesos.",
        "El marcador quedó 2:1.",
        "Llámame al 300 123 4567.",
        "Tengo 25 años y mi mamá también.",
    ],
)
def test_text_without_times_is_left_alone(text):
    assert say_times(text) == text


def test_the_gate_drops_only_the_text_it_was_given_once():
    gate = SpokenTextGate()
    gate.drop("Perfecto, déjame revisar horarios disponibles.")
    assert gate.should_drop("Perfecto, déjame revisar horarios disponibles.")
    # Dropped once: the same words in a later reply are spoken
    assert not gate.should_drop("Perfecto, déjame revisar horarios disponibles.")
    assert not gate.should_drop("Ya te reviso, dame un momento.")


def test_the_gate_forgets_everything_on_an_interruption():
    gate = SpokenTextGate()
    gate.drop("Déjame confirmar el horario.")
    gate.clear()
    assert not gate.should_drop("Déjame confirmar el horario.")


def test_the_tts_transform_drops_gated_text_and_says_times_in_words():
    async def scenario():
        gate = SpokenTextGate()
        transform = spoken_text_transform(gate)
        gate.drop("Perfecto, un momento y lo dejo reservado.")
        assert await transform("Perfecto, un momento y lo dejo reservado.", "sentence") == ""
        assert (
            await transform("Quedó para mañana a las 10:00 a. m.", "sentence")
            == "Quedó para mañana a las diez de la mañana"
        )

    asyncio.run(scenario())


def test_the_realtime_engine_shares_one_gate_between_its_brain_and_its_voice():
    settings = Settings(
        voice_engine=ENGINE_OPENAI_REALTIME,
        openai_api_key="sk-test",
        tts_provider="elevenlabs",
        elevenlabs_api_key="el-test",
    )
    engine = build_engine(
        settings,
        system_prompt="Eres Sofía.",
        language_code="es",
        voice_id=None,
        usage=CallUsage(),
        label="test",
    )
    assert isinstance(engine.tts, ElevenLabsTTSService)
    transforms = [t for _type, t in engine.tts._text_transforms]
    assert any(getattr(t, "gate", None) is engine.llm.spoken_text_gate for t in transforms)
