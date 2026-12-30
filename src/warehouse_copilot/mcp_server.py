"""Read-only MCP server exposing the same tools. The write tool is deliberately NOT exposed:
a protocol client cannot bypass the human-approval graph, because there is nothing to call."""
from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import tools
from .state import AppContext


def create_server(ctx: AppContext) -> MCPServer:
    srv = MCPServer("warehouse-copilot")

    @srv.tool()
    def kpis() -> dict:
        """Delivered-order late rate, average delay and open-order counts."""
        return tools.kpis(ctx)

    @srv.tool()
    def at_risk_orders(limit: int = 10, state: str | None = None, not_yet_due_only: bool = False) -> dict:
        """Late open orders, most overdue first. With not_yet_due_only, open orders not due yet, highest risk first.
        state is a 2-letter Brazilian state code."""
        return tools.at_risk_orders(ctx, limit, state, not_yet_due_only)

    @srv.tool()
    def explain_order(order_id: str) -> dict:
        """Facts, risk score and risk factors for one order (32-hex id)."""
        return tools.explain_order(ctx, order_id)

    @srv.tool()
    def missing_dimensions(limit: int = 10) -> dict:
        """Products missing weight/dimensions with estimates and intervals."""
        return tools.missing_dimensions(ctx, limit)

    return srv


def main(raw_dir: str, as_of: str | None = None) -> None:  # pragma: no cover - needs a stdio MCP client
    srv = create_server(AppContext.build(Path(raw_dir), as_of=as_of))
    srv.run()
