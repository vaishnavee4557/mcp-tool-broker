"""
Read-only classification must come from the HTTP method, not from words in a
tool's description.

Regression: a GET endpoint whose description said "each period's start, end"
was dropped from retrieval because "start" is a generic write marker.
"""

from __future__ import annotations

import asyncio
import warnings

import httpx
from fastmcp import Client, FastMCP

from mcp_broker import mcp_gateway
from mcp_broker.cli import is_read_only_tool
from mcp_broker.models import ToolDescriptor
from mcp_broker.openapi_metadata import tag_component_with_http_method

SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "test", "version": "1"},
    "servers": [{"url": "http://api.invalid"}],
    "paths": {
        "/params/time-outside-range": {
            "get": {
                "operationId": "getParamTimeOutsideRange",
                "description": (
                    "List periods outside the range with each "
                    "period's start, end and duration."
                ),
                "responses": {"200": {"description": "ok"}},
            },
        },
        "/x": {
            "post": {
                "operationId": "create_x",
                "description": "Create an x.",
                "responses": {"200": {"description": "ok"}},
            },
        },
    },
}


def _discover_tools() -> dict[str, ToolDescriptor]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        server = FastMCP.from_openapi(
            openapi_spec=SPEC,
            client=httpx.AsyncClient(base_url="http://api.invalid"),
            mcp_component_fn=tag_component_with_http_method,
        )

    gateway = mcp_gateway.MCPGateway({"brain": "http://unused"})

    original_client = mcp_gateway.Client
    mcp_gateway.Client = lambda _url: Client(server)
    try:
        tools = asyncio.run(gateway.list_tools("brain"))
    finally:
        mcp_gateway.Client = original_client

    return {tool.name: tool for tool in tools}


def test_get_tool_with_write_word_in_description_is_read_only() -> None:
    tool = _discover_tools()["getParamTimeOutsideRange"]

    assert tool.http_method == "GET"
    assert tool.api_path == "/params/time-outside-range"
    assert "start" in tool.description
    assert is_read_only_tool(tool) is True


def test_post_create_tool_is_not_read_only() -> None:
    tool = _discover_tools()["create_x"]

    assert tool.http_method == "POST"
    assert is_read_only_tool(tool) is False


def test_keyword_fallback_still_applies_without_method_or_annotation() -> None:
    bare_get = ToolDescriptor(
        server_name="s",
        name="get_periods",
        description="each period's start",
    )
    bare_read = ToolDescriptor(
        server_name="s",
        name="get_periods",
        description="List periods.",
    )

    assert is_read_only_tool(bare_get) is False
    assert is_read_only_tool(bare_read) is True


def test_http_method_alone_marks_tool_read_only() -> None:
    tool = ToolDescriptor(
        server_name="s",
        name="get_periods",
        description="each period's start",
        http_method="get",
    )

    assert is_read_only_tool(tool) is True


def test_policy_read_only_override_wins() -> None:
    tool = ToolDescriptor.model_validate(
        {
            "server_name": "s",
            "name": "search_reports",
            "description": "Start a report search.",
            "http_method": "POST",
            "policy": {"read_only": True},
        }
    )

    assert is_read_only_tool(tool) is True
