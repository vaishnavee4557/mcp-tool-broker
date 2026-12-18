"""
Factigent chat API: the broker's tool workflow over HTTP.

POST /v1/chat answers one question, using the same engine as the CLI
(mcp_broker.chat_engine). Conversations are stored in PostgreSQL, so a
client continues one by sending back the conversation_id it was given.

Run:
    PYTHONPATH=src uvicorn mcp_broker.api:app --port 8100
"""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from mcp_broker.chat_engine import EngineResources, build_engine
from mcp_broker.conversation_store import ConversationStore
from mcp_broker.db import Database
from mcp_broker.guardrails_service import FactigentGuardrails
from mcp_broker.models import UserContext
from mcp_broker.settings import get_settings

MAX_HISTORY_TURNS = 10

# Identifiers found in earlier tool results, per conversation, so that a
# follow-up like "and its motor current?" can reuse the machine. Kept in
# memory: lost on restart, which only means the LLM asks again.
MAX_CONTEXTS_IN_MEMORY = 1000

NO_ANSWER_MESSAGE = (
    "I could not find data to answer that. Try naming the machine and "
    "the parameter, for example \"What is the brush RPM of "
    "Capsule_Polishing today?\"."
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    conversation_id: str | None = Field(
        default=None,
        description="Leave out to start a new conversation.",
    )


class ToolCall(BaseModel):
    server: str
    tool: str
    arguments: dict[str, Any]
    success: bool


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    status: Literal["answered", "input_blocked", "no_answer"] = Field(
        description=(
            "answered: answer is the reply. input_blocked: the question "
            "was refused by the input guardrails and answer says why. "
            "no_answer: no API returned data that could answer it."
        )
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="The API tools called to produce the answer, in order.",
    )


class HealthResponse(BaseModel):
    status: str
    tools: int
    read_only_tools: int


class AppState:
    """Objects created once at startup and shared by every request."""

    db: Database
    conversation_store: ConversationStore
    resources: EngineResources
    contexts: OrderedDict[str, dict[str, list[Any]]]


state = AppState()


def _debug_enabled() -> bool:
    return os.getenv("BROKER_DEBUG", "false").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    state.db = Database()
    await state.db.open()
    state.resources = None  # type: ignore[assignment]

    try:
        state.conversation_store = ConversationStore(state.db)
        await state.conversation_store.ensure_schema()

        state.resources = await build_engine(
            settings=settings,
            db=state.db,
            guardrails=FactigentGuardrails(),
            debug=_debug_enabled(),
        )
        state.contexts = OrderedDict()

        print(
            f"Factigent chat API ready: {state.resources.tool_count} tools, "
            f"{state.resources.read_only_tool_count} read-only."
        )

        yield
    finally:
        if getattr(state, "resources", None) is not None:
            await state.resources.close()

        await state.db.close()


app = FastAPI(
    title="Factigent Chat API",
    description=(
        "Ask plant questions in plain language. The broker picks the "
        "Factigent APIs that can answer, calls them, and replies."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": "Factigent MCP Tool Broker",
        "status": "running",
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        tools=state.resources.tool_count,
        read_only_tools=state.resources.read_only_tool_count,
    )


def _context_for(conversation_id: str) -> dict[str, list[Any]]:
    contexts = state.contexts
    context = contexts.pop(conversation_id, None)

    if context is None:
        context = {}

    contexts[conversation_id] = context

    while len(contexts) > MAX_CONTEXTS_IN_MEMORY:
        contexts.popitem(last=False)

    return context


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    x_user_id: str = Header(
        ...,
        alias="X-User-Id",
        description=(
            "The user asking. Trusted as given for now; it will come from "
            "the Factigent login once user identity is in place."
        ),
    ),
) -> ChatResponse:
    user_id = x_user_id.strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="X-User-Id cannot be empty.")

    # Until user identity and site permissions exist, every caller gets
    # the same access as the CLI.
    user = UserContext(user_id=user_id, roles={"admin"})
    store = state.conversation_store

    conversation_id = request.conversation_id

    if conversation_id:
        try:
            exists = await store.exists(
                user_id=user_id,
                conversation_id=conversation_id,
            )
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="conversation_id is not a valid id.",
            )

        if not exists:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        history = await store.get_recent_turns(
            user_id=user_id,
            conversation_id=conversation_id,
            limit=MAX_HISTORY_TURNS,
        )
    else:
        conversation_id = await store.create_conversation(user_id=user_id)
        history = []

    outcome = await state.resources.engine.answer(
        query=request.query,
        user=user,
        history=history,
        conversation_context=_context_for(conversation_id),
    )

    if outcome.status == "input_blocked":
        return ChatResponse(
            conversation_id=conversation_id,
            answer=outcome.answer or "",
            status="input_blocked",
        )

    if outcome.status in {"llm_auth_error", "llm_error"}:
        raise HTTPException(
            status_code=502,
            detail=f"The language model call failed: {outcome.error}",
        )

    if outcome.status == "no_answer":
        answer = NO_ANSWER_MESSAGE
        status = "no_answer"
    else:
        answer = outcome.answer or ""
        status = "answered"

    await store.add_message(
        user_id=user_id,
        conversation_id=conversation_id,
        role="user",
        content=outcome.query or request.query,
    )
    await store.add_message(
        user_id=user_id,
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
    )

    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
        status=status,
        tool_calls=[
            ToolCall(
                server=call.server,
                tool=call.tool,
                arguments=call.arguments,
                success=call.success,
            )
            for call in outcome.tool_calls
        ],
    )
