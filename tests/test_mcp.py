import asyncio

from warehouse_copilot.mcp_server import create_server


def test_mcp_exposes_only_read_tools_and_they_work(ctx):
    srv = create_server(ctx)
    tools = asyncio.run(srv.list_tools())
    names = {t.name for t in tools}
    assert names == {"kpis", "at_risk_orders", "explain_order", "missing_dimensions"}
    assert not any("expedite" in n for n in names)
    res = asyncio.run(srv.call_tool("kpis", {}))
    assert res is not None
