from __future__ import annotations

from typing import Any

from mcp.types import ToolAnnotations

READ_ONLY_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def tag_component_with_http_method(route: Any, component: Any) -> None:
    """
    Publish each operation's HTTP method to MCP clients.

    FastMCP does not expose the OpenAPI method on generated tools, so the
    broker would otherwise have to guess read-only status from words in the
    description. Set the standard MCP readOnlyHint annotation and carry the
    method and path in the tool's _meta.
    """

    method = str(getattr(route, "method", "") or "").strip().upper()

    if not method:
        return

    if hasattr(component, "annotations"):
        existing = component.annotations
        data = (
            existing.model_dump(exclude_none=True)
            if existing is not None
            else {}
        )
        data["read_only_hint"] = method in READ_ONLY_HTTP_METHODS
        component.annotations = ToolAnnotations(**data)

    component.meta = {
        **(component.meta or {}),
        "http_method": method,
        "api_path": str(getattr(route, "path", "") or ""),
    }
