import uuid

import pytest

from warehouse_copilot.agent import build_agent
from warehouse_copilot.fixture import make_fixture
from warehouse_copilot.state import AppContext


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("olist")
    make_fixture(d)
    return d


@pytest.fixture(scope="session")
def ctx(raw):
    return AppContext.build(raw)


@pytest.fixture()
def agent(ctx):
    return build_agent(ctx)


@pytest.fixture()
def cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


@pytest.fixture(scope="session")
def open_oid(ctx):
    return ctx.open_orders()["order_id"].iloc[0]
