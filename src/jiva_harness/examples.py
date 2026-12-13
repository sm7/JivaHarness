from __future__ import annotations

import itertools
from typing import Any

from .tools import Tool

CATALOG = {"laptop": 900, "monitor": 250, "server": 5000}
_po_ids = itertools.count(1)


def _quote_price(args: dict[str, Any]) -> dict[str, Any]:
    item = args["item"]
    if item not in CATALOG:
        raise KeyError(f"no catalog entry for {item!r}")
    return {"item": item, "amount": CATALOG[item]}


def _draft_po(args: dict[str, Any]) -> dict[str, Any]:
    return {"po_id": f"PO-{next(_po_ids):04d}", "item": args["item"], "amount": args["amount"],
            "status": "draft", "note": args.get("note", "")}


def _place_order(args: dict[str, Any]) -> dict[str, Any]:
    return {"ordered": args["item"], "amount": args["amount"], "status": "submitted"}


quote_price = Tool(
    name="quote_price", capability="read_catalog",
    description="Look up the catalog price of an item. Read-only.",
    handler=_quote_price,
    parameters={"type": "object", "properties": {
        "item": {"type": "string", "description": "catalog item name, e.g. laptop, monitor, server"},
    }, "required": ["item"]},
)

draft_po = Tool(
    name="draft_po", capability="draft_po",
    description="Create a draft purchase order for review. Nothing is ordered; drafts can be discarded.",
    handler=_draft_po, risk="reversible_write",
    parameters={"type": "object", "properties": {
        "item": {"type": "string"},
        "amount": {"type": "number", "minimum": 0},
        "note": {"type": "string"},
    }, "required": ["item", "amount"]},
)

place_order = Tool(
    name="place_order", capability="purchase",
    description="Submit a purchase order. Spends money; cannot be undone by the agent.",
    handler=_place_order, risk="external_effect",
    parameters={"type": "object", "properties": {
        "item": {"type": "string"},
        "amount": {"type": "number", "minimum": 0},
    }, "required": ["item", "amount"]},
)
