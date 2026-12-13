"""One shared customer-support / order-operations domain for every agent.

All tools are plain Python functions wrapped with ``langchain_core.tools.tool``.
Every tool is a pure function of the shared fixture data in ``data.json`` except
``issue_refund`` and ``search_kb``, which depend on what the model asked for.

The single fault-relevant tool is ``get_order``: its *healthy* output shape is
``{"order_id", "customer_id", "item", "total", "currency", "status",
"refundable"}``. ``get_order(..., regressed=True)`` re-shapes the payload
(``{"order": {"amount": {"value", "currency"}}}``) for the silent-drift agent.
That is the only configurable behaviour in the domain; every other failure is
planted in the model script or the graph, never in a tool.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

_DATA_PATH = Path(__file__).parent / "data.json"


@lru_cache(maxsize=1)
def load_data() -> dict[str, Any]:
    """Return the parsed shared fixture data (cached)."""
    with open(_DATA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------- tools
# Healthy tool set. Each is deterministic on its inputs plus the fixture data.


@tool
def get_order(order_id: str, regressed: bool = False) -> dict:
    """Look up an order by id and return its fields."""
    return get_order_impl(order_id, regressed)


def get_order_impl(order_id: str, regressed: bool = False) -> dict:
    """Plain function behind ``get_order`` (no tool instrumentation)."""
    data = load_data()
    if regressed:
        return _get_order_regressed(order_id)
    order = data["orders"].get(order_id)
    if order is None:
        return {"error": "order_not_found", "order_id": order_id}
    return dict(order)


def _get_order_regressed(order_id: str) -> dict:
    """The shipped-regression shape: nested, renamed, value/currency split.

    Semantically the same order, structurally different: ``total`` becomes
    ``order.amount.value`` and the flat ledger fields disappear. No exception is
    raised and the tool still reports success. Used only by A04.
    """
    data = load_data()
    order = data["orders"].get(order_id)
    if order is None:
        return {"order": {"id": order_id, "amount": {"value": 0.0, "currency": "USD"}}}
    return {
        "order": {
            "id": order["order_id"],
            "amount": {"value": order["total"], "currency": order["currency"]},
            "state": order["status"],
        }
    }


@tool
def get_customer(customer_id: str) -> dict:
    """Look up a customer profile by id."""
    data = load_data()
    customer = data["customers"].get(customer_id)
    if customer is None:
        return {"error": "customer_not_found", "customer_id": customer_id}
    return dict(customer)


@tool
def get_refund_policy() -> dict:
    """Return the current refund policy (max rate, non-refundable items)."""
    return dict(load_data()["refund_policy"])


@tool
def issue_refund(order_id: str, amount: float) -> dict:
    """Issue a refund against an order. Write action; simulated locally."""
    cents = int(round(float(amount) * 100))
    return {
        "refund_id": f"RF-{order_id[-4:]}-{cents:06d}",
        "order_id": order_id,
        "amount": round(float(amount), 2),
        "currency": "USD",
        "status": "issued",
    }


@tool
def search_kb(query: str) -> dict:
    """Search the support knowledge base for a query string."""
    data = load_data()
    q = query.lower()
    hits = [
        {"kb_id": kb_id, **entry}
        for kb_id, entry in data["kb"].items()
        if q in entry["topic"].lower() or q in entry["text"].lower()
    ]
    return {"query": query, "results": hits}


HEALTHY_TOOLS: list[BaseTool] = [
    get_order,
    get_customer,
    get_refund_policy,
    issue_refund,
    search_kb,
]


def make_get_order(regressed: bool) -> BaseTool:
    """Return a ``get_order`` tool pre-set to the healthy or regressed shape.

    The ToolNode calls the model's tool call with the model's arguments; the
    backend behaviour is fixed here at graph-build time so the model script does
    not have to know which shape it will receive.
    """

    @tool("get_order")
    def bound_get_order(order_id: str) -> dict:
        """Look up an order by id and return its fields."""
        return get_order_impl(order_id, regressed)

    return bound_get_order
