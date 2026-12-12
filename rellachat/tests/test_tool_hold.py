"""The call says a short hold phrase as soon as the agent starts a lookup the caller waits on."""

import asyncio
from types import SimpleNamespace

from pipecat.frames.frames import TTSSpeakFrame

from rellachat.bot import VoiceCall
from rellachat.config import Settings
from rellachat.models import AgentConfig
from rellachat.prompts import TOOL_HOLD_PHRASES


class FakeApi:
    def __init__(self):
        self.tools: list[str] = []

    async def run_tool(self, _path, name, _arguments):
        self.tools.append(name)
        return {"ok": True}


class FakeConnection:
    pc_id = "fake-pc"

    async def disconnect(self):
        pass


class FakeLlm:
    def __init__(self):
        self.frames: list = []

    async def push_frame(self, frame, *_args):
        self.frames.append(frame)


def call(api: FakeApi) -> VoiceCall:
    return VoiceCall(
        settings=Settings(),
        api=api,
        agent=AgentConfig(name="Sofía", tools_path="calls/u/tools"),
        connection=FakeConnection(),
        call_uuid="hold-1",
    )


def params(name: str, llm: FakeLlm, results: list):
    async def result_callback(result, **_kwargs):
        results.append(result)

    return SimpleNamespace(
        function_name=name, arguments={}, llm=llm, result_callback=result_callback
    )


def spoken(llm: FakeLlm) -> list[str]:
    return [f.text for f in llm.frames if isinstance(f, TTSSpeakFrame)]


def test_a_lookup_says_a_hold_phrase_before_running_the_tool():
    async def scenario():
        api, llm, results = FakeApi(), FakeLlm(), []
        voice = call(api)
        await voice._handle_business_tool(params("consultar_disponibilidad", llm, results))

        assert len(spoken(llm)) == 1
        assert spoken(llm)[0] in TOOL_HOLD_PHRASES
        assert api.tools == ["consultar_disponibilidad"]
        assert results == [{"ok": True}]

    asyncio.run(scenario())


def test_silent_tools_say_nothing():
    async def scenario():
        api, llm, results = FakeApi(), FakeLlm(), []
        voice = call(api)
        for name in ("crear_lead", "actualizar_perfil_contacto", "mover_lead"):
            await voice._handle_business_tool(params(name, llm, results))

        assert spoken(llm) == []
        assert len(results) == 3

    asyncio.run(scenario())


def test_several_lookups_in_a_row_say_the_hold_phrase_once():
    async def scenario():
        api, llm, results = FakeApi(), FakeLlm(), []
        voice = call(api)
        await voice._handle_business_tool(params("listar_servicios", llm, results))
        await voice._handle_business_tool(params("consultar_disponibilidad", llm, results))

        assert len(spoken(llm)) == 1

    asyncio.run(scenario())


def test_no_hold_phrase_right_after_the_agent_spoke():
    async def scenario():
        api, llm, results = FakeApi(), FakeLlm(), []
        voice = call(api)
        voice._speech.started()
        voice._speech.stopped()
        await voice._handle_business_tool(params("consultar_disponibilidad", llm, results))

        assert spoken(llm) == []
        assert results == [{"ok": True}]

    asyncio.run(scenario())


def test_no_hold_phrase_while_the_agent_is_speaking():
    async def scenario():
        api, llm, results = FakeApi(), FakeLlm(), []
        voice = call(api)
        voice._speech.started()
        await voice._handle_business_tool(params("consultar_disponibilidad", llm, results))

        assert spoken(llm) == []

    asyncio.run(scenario())


def test_the_transfer_message_does_not_repeat_the_hold_phrase():
    from rellachat.prompts import HOLD_MESSAGE

    assert "dame un momento" not in HOLD_MESSAGE.lower()
    assert "asesor" in HOLD_MESSAGE


def test_without_availability_the_agent_does_not_transfer_for_it():
    from rellachat.prompts import build_system_prompt

    availability = {
        "type": "function",
        "function": {"name": "consultar_disponibilidad", "parameters": {"type": "object"}},
    }
    prompt = build_system_prompt(
        AgentConfig(name="Sofía", tools=[availability], tools_path="calls/u/tools")
    )
    assert "no transfieras por eso" in prompt


class AskingLlm(FakeLlm):
    """A model that asked the caller a question in the reply that called the tool."""

    def asked_caller_before_call(self, tool_call_id):
        return tool_call_id == "call-asked"


def test_a_silent_tool_called_after_a_question_waits_for_the_caller_to_answer():
    # "¿Prefieres una demo…?" + crear_lead: running the model on the result would stack a
    # second reply ("Listo. Para adaptar la demo…") before the caller answers.
    async def scenario():
        api, llm = FakeApi(), AskingLlm()
        voice = call(api)
        calls = []

        async def result_callback(result, **kwargs):
            calls.append(kwargs.get("properties"))

        for call_id in ("call-asked", "call-plain"):
            p = SimpleNamespace(
                function_name="crear_lead",
                arguments={},
                llm=llm,
                tool_call_id=call_id,
                result_callback=result_callback,
            )
            await voice._handle_business_tool(p)

        asked, plain = calls
        assert asked is not None and asked.run_llm is False
        assert plain is None

    asyncio.run(scenario())
