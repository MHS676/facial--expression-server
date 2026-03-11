"""
Customer profile model – stores identity, expression history, and profile image.
"""

import os
import uuid
from datetime import datetime

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient, DESCENDING

load_dotenv()

_client = MongoClient(os.getenv("MONGO_URI"), tlsCAFile=certifi.where())
_db = _client[os.getenv("DB_NAME", "facial_expression_db")]
customers_col = _db["customers"]

# Indexes (idempotent)
customers_col.create_index("customer_id", unique=True)
customers_col.create_index("dominant_expression")
customers_col.create_index("last_seen")

EXPRESSIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _gen_id() -> str:
    return f"CUST-{uuid.uuid4().hex[:6].upper()}"


def _serialize(doc: dict) -> dict:
    if not doc:
        return doc
    for k in ("first_seen", "last_seen"):
        if k in doc and hasattr(doc[k], "isoformat"):
            doc[k] = doc[k].isoformat()
    return doc


# ── Write operations ───────────────────────────────────────────────────────────

def create_customer(
    face_sig: list,
    profile_img: str,
    expression: str,
    confidence: float,
) -> str:
    """Create a new customer profile and return customer_id."""
    cid = _gen_id()
    now = datetime.utcnow()
    counts = {e: 0 for e in EXPRESSIONS}
    # NOTE: counts start at 0 – actual readings are written later by
    # update_visit_expression_bulk() to avoid double-counting the first frame.
    customers_col.insert_one(
        {
            "customer_id": cid,
            "first_seen": now,
            "last_seen": now,
            "visit_count": 1,
            "profile_image": profile_img,
            "face_signature": face_sig,
            "expression_counts": counts,
            "dominant_expression": expression,
            "total_readings": 0,
        }
    )
    return cid


def update_expression(cid: str, expression: str, confidence: float) -> None:
    """Add one expression reading to an existing customer.
    NOTE: profile_image and face_signature are intentionally never updated here –
    they are set once on create_customer() and identify the customer permanently.
    """
    customers_col.update_one(
        {"customer_id": cid},
        {
            "$inc": {
                "total_readings": 1,
                f"expression_counts.{expression}": 1,
            },
            "$set": {"last_seen": datetime.utcnow()},
        },
    )
    # Recalculate dominant expression from all accumulated counts
    doc = customers_col.find_one({"customer_id": cid}, {"expression_counts": 1})
    if doc and doc.get("expression_counts"):
        dom = max(doc["expression_counts"], key=lambda k: doc["expression_counts"][k])
        customers_col.update_one(
            {"customer_id": cid}, {"$set": {"dominant_expression": dom}}
        )


def increment_visit(cid: str) -> None:
    """Record a new visit for a returning customer."""
    customers_col.update_one(
        {"customer_id": cid},
        {"$inc": {"visit_count": 1}, "$set": {"last_seen": datetime.utcnow()}},
    )


def bump_expression(cid: str, expression: str, dominant: str | None = None) -> None:
    """
    Lightweight per-frame write: $inc total_readings and expression_counts.
    If dominant is provided, also updates dominant_expression in the same op.
    No extra DB read needed – caller computes dominant from in-memory visit_counts.
    """
    set_payload: dict = {"last_seen": datetime.utcnow()}
    if dominant:
        set_payload["dominant_expression"] = dominant
    customers_col.update_one(
        {"customer_id": cid},
        {
            "$inc": {
                "total_readings": 1,
                f"expression_counts.{expression}": 1,
            },
            "$set": set_payload,
        },
    )


def recalc_dominant(cid: str) -> dict | None:
    """
    Read current expression_counts from DB, determine dominant, write it back.
    Called once per visit at finalization. Returns summary dict or None.
    """
    doc = customers_col.find_one(
        {"customer_id": cid},
        {"expression_counts": 1, "total_readings": 1, "_id": 0},
    )
    if not doc:
        return None
    counts = doc.get("expression_counts") or {}
    total  = doc.get("total_readings", 0)
    if not counts or total == 0:
        return None
    dom = max(counts, key=lambda k: counts[k])
    customers_col.update_one(
        {"customer_id": cid}, {"$set": {"dominant_expression": dom}}
    )
    return {"dominant_expression": dom, "total": total}


def update_visit_expression_bulk(cid: str, visit_counts: dict) -> None:
    """
    Write all expression counts accumulated during ONE visit in a single DB call.
    Recalculates dominant_expression from the full lifetime totals.
    NOTE: profile_image and face_signature are never touched here.
    """
    inc_payload: dict = {"total_readings": sum(visit_counts.values())}
    for expr, count in visit_counts.items():
        if count > 0:
            inc_payload[f"expression_counts.{expr}"] = count

    customers_col.update_one(
        {"customer_id": cid},
        {
            "$inc": inc_payload,
            "$set": {"last_seen": datetime.utcnow()},
        },
    )

    # Recalculate dominant from full lifetime counts
    doc = customers_col.find_one({"customer_id": cid}, {"expression_counts": 1})
    if doc and doc.get("expression_counts"):
        dom = max(doc["expression_counts"], key=lambda k: doc["expression_counts"][k])
        customers_col.update_one(
            {"customer_id": cid}, {"$set": {"dominant_expression": dom}}
        )


# ── Read operations ────────────────────────────────────────────────────────────

def get_all_signatures() -> list:
    """Return customer_id + face_signature for all customers (used for identity matching)."""
    return list(
        customers_col.find({}, {"customer_id": 1, "face_signature": 1, "_id": 0})
    )


def get_customers(emotion: str = None, limit: int = 100) -> list:
    query = {} if not emotion else {"dominant_expression": emotion}
    docs = list(
        customers_col.find(query, {"face_signature": 0, "_id": 0})
        .sort("last_seen", DESCENDING)
        .limit(limit)
    )
    return [_serialize(d) for d in docs]


def get_customer(cid: str) -> dict | None:
    doc = customers_col.find_one({"customer_id": cid}, {"face_signature": 0, "_id": 0})
    return _serialize(doc) if doc else None


def get_emotion_summary() -> list:
    pipeline = [
        {"$group": {"_id": "$dominant_expression", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    return [
        {"expression": r["_id"], "count": r["count"]}
        for r in customers_col.aggregate(pipeline)
    ]


def get_total_count() -> int:
    return customers_col.count_documents({})
