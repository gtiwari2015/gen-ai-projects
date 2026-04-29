from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

_CUSTOMERS = {
    "CUST-1001": {
        "name": "Aarav Singh",
        "tier": "gold",
        "lifetime_value_usd": 3260,
        "region": "IN",
    },
    "CUST-1002": {
        "name": "Sara Johnson",
        "tier": "standard",
        "lifetime_value_usd": 420,
        "region": "US",
    },
}

_ORDERS = {
    "ORD-9001": {
        "customer_id": "CUST-1001",
        "total_usd": 249.0,
        "days_since_delivery": 5,
        "status": "delivered",
        "issue": "headphones left ear not working",
    },
    "ORD-9002": {
        "customer_id": "CUST-1002",
        "total_usd": 129.0,
        "days_since_delivery": 23,
        "status": "delivered",
        "issue": "requested return due to changed mind",
    },
}

_VALID_SPECIALIST_NAMES = {
    "orchestrator",
    "policy-specialist",
    "logistics-specialist",
    "customer-comms-specialist",
}


def _memory_file_for(agent_name: str) -> Path:
    safe_name = agent_name.strip().lower()
    return Path(__file__).resolve().parent / "knowledge" / "memory" / f"{safe_name}.md"


@tool
def lookup_customer_profile(customer_id: str) -> dict:
    """Lookup customer profile by customer id, for example CUST-1001."""
    return _CUSTOMERS.get(customer_id, {"error": "customer_not_found"})


@tool
def get_order_snapshot(order_id: str) -> dict:
    """Fetch order details by order id, for example ORD-9001."""
    return _ORDERS.get(order_id, {"error": "order_not_found"})


@tool
def estimate_refund_amount(
    order_total_usd: float,
    days_since_delivery: int,
    damaged_or_defective: bool,
) -> dict:
    """Estimate refund amount using a simple policy heuristic."""
    if damaged_or_defective:
        amount = round(order_total_usd, 2)
        reason = "full_refund_defective_item"
    elif days_since_delivery <= 7:
        amount = round(order_total_usd * 0.9, 2)
        reason = "partial_refund_with_restock_fee_waiver"
    elif days_since_delivery <= 30:
        amount = round(order_total_usd * 0.75, 2)
        reason = "partial_refund_standard_return_window"
    else:
        amount = 0.0
        reason = "outside_return_window"

    return {"estimated_refund_usd": amount, "policy_reason": reason}


@tool
def suggest_shipping_resolution(delayed_days: int, tier: str) -> dict:
    """Suggest compensation for delayed shipments based on delay and customer tier."""
    if delayed_days <= 0:
        return {"resolution": "no_shipping_issue", "credit_usd": 0}

    base_credit = 5 if delayed_days <= 2 else 15 if delayed_days <= 5 else 25
    multiplier = 1.5 if tier.lower() == "gold" else 1.0
    credit = round(base_credit * multiplier, 2)
    return {"resolution": "offer_store_credit", "credit_usd": credit}


@tool
def get_specialist_memory(agent_name: str) -> dict:
    """Read persistent memory notes for a specialist agent."""
    normalized = agent_name.strip().lower()
    if normalized not in _VALID_SPECIALIST_NAMES:
        return {"error": "invalid_agent_name", "valid_names": sorted(_VALID_SPECIALIST_NAMES)}

    memory_path = _memory_file_for(normalized)
    if not memory_path.exists():
        return {"agent_name": normalized, "notes": ""}

    return {"agent_name": normalized, "notes": memory_path.read_text(encoding="utf-8")}


@tool
def save_specialist_memory(agent_name: str, note: str) -> dict:
    """Append a persistent memory note for a specialist agent."""
    normalized = agent_name.strip().lower()
    if normalized not in _VALID_SPECIALIST_NAMES:
        return {"error": "invalid_agent_name", "valid_names": sorted(_VALID_SPECIALIST_NAMES)}

    clean_note = note.strip()
    if not clean_note:
        return {"error": "empty_note"}

    memory_path = _memory_file_for(normalized)
    memory_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    with memory_path.open("a", encoding="utf-8") as f:
        f.write(f"- [{timestamp}] {clean_note}\n")

    return {"agent_name": normalized, "saved": True, "path": str(memory_path)}
