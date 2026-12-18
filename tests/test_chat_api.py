"""
/v1/chat contract, with the engine and conversation store replaced by
fakes so no database, MCP server or LLM is needed.
"""

from collections import OrderedDict
import uuid

from fastapi.testclient import TestClient

from mcp_broker import api
from mcp_broker.chat_engine import ChatOutcome, ToolCallRecord


class FakeStore:
    def __init__(self):
        self.conversations = {}
        self.messages = []

    async def create_conversation(self, *, user_id):
        conversation_id = str(uuid.uuid4())
        self.conversations[conversation_id] = user_id
        return conversation_id

    async def exists(self, *, user_id, conversation_id):
        uuid.UUID(conversation_id)
        return self.conversations.get(conversation_id) == user_id

    async def get_recent_turns(self, *, user_id, conversation_id, limit):
        return [m for m in self.messages if m[0] == conversation_id]

    async def add_message(self, *, user_id, conversation_id, role, content):
        self.messages.append((conversation_id, role, content))


class FakeEngine:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def answer(self, *, query, user, history, conversation_context):
        self.calls.append((query, user.user_id, list(history)))
        return self.outcome


class FakeResources:
    def __init__(self, engine):
        self.engine = engine
        self.tool_count = 2
        self.read_only_tool_count = 2


def client_with(outcome):
    api.state.conversation_store = FakeStore()
    api.state.resources = FakeResources(FakeEngine(outcome))
    api.state.contexts = OrderedDict()
    # No "with": the lifespan, which connects to real services, is skipped.
    return TestClient(api.app)


def ask(client, body, user="u1"):
    return client.post("/v1/chat", json=body, headers={"X-User-Id": user})


def test_answer_with_tool_calls_and_stored_messages():
    client = client_with(
        ChatOutcome(
            status="answered",
            answer="Line 2 has 9 machines.",
            query="Which machines are on Line 2?",
            tool_calls=[ToolCallRecord("brain", "getPlantLayout", {"line": "2"}, True)],
        )
    )
    response = ask(client, {"query": "Which machines are on Line 2?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "Line 2 has 9 machines."
    assert body["tool_calls"] == [
        {"server": "brain", "tool": "getPlantLayout", "arguments": {"line": "2"}, "success": True}
    ]
    roles = [m[1] for m in api.state.conversation_store.messages]
    assert roles == ["user", "assistant"]


def test_follow_up_gets_history_and_only_owner_can_continue():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    first = ask(client, {"query": "q"}).json()
    ask(client, {"query": "follow up", "conversation_id": first["conversation_id"]})
    _, _, history = api.state.resources.engine.calls[-1]
    assert [m[1] for m in history] == ["user", "assistant"]

    other = ask(client, {"query": "x", "conversation_id": first["conversation_id"]}, user="u2")
    assert other.status_code == 404


def test_blocked_input_is_not_stored():
    client = client_with(ChatOutcome(status="input_blocked", answer="Not allowed."))
    body = ask(client, {"query": "bad"}).json()
    assert body["status"] == "input_blocked"
    assert body["answer"] == "Not allowed."
    assert api.state.conversation_store.messages == []


def test_no_answer_gives_a_hint():
    client = client_with(ChatOutcome(status="no_answer", query="q"))
    body = ask(client, {"query": "q"}).json()
    assert body["status"] == "no_answer"
    assert "machine" in body["answer"]


def test_llm_failure_is_502_and_bad_input_is_rejected():
    client = client_with(ChatOutcome(status="llm_error", error="timeout"))
    assert ask(client, {"query": "q"}).status_code == 502
    assert client.post("/v1/chat", json={"query": "q"}).status_code == 422
    assert ask(client, {"query": ""}).status_code == 422
    assert ask(client, {"query": "q", "conversation_id": "not-a-uuid"}).status_code == 400
