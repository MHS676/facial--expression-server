import os
import ssl
from datetime import datetime
from pymongo import MongoClient
from dotenv import load_dotenv
import certifi

load_dotenv()

client = MongoClient(
    os.getenv("MONGO_URI"),
    tlsCAFile=certifi.where(),
)
db = client[os.getenv("DB_NAME", "facial_expression_db")]


# ── Collections ──────────────────────────────────────────────
agents_col       = db["agents"]
expressions_col  = db["expressions"]
sessions_col     = db["sessions"]


# ── Helper: map FER labels → friendly display names ─────────
EXPRESSION_MAP = {
    "happy":    "Happy 😊",
    "surprise": "Smiley 😃",
    "disgust":  "Sulk 😒",
    "sad":      "Sad 😢",
    "angry":    "Angry 😡",
    "fear":     "Fearful 😨",
    "neutral":  "Neutral 😐",
}


def save_expression(agent_id: str, expression: str, confidence: float, session_id: str):
    """Persist a single expression reading."""
    doc = {
        "agent_id":   agent_id,
        "session_id": session_id,
        "expression": expression,
        "display":    EXPRESSION_MAP.get(expression, expression),
        "confidence": round(confidence, 4),
        "timestamp":  datetime.utcnow(),
    }
    expressions_col.insert_one(doc)
    return doc


def get_expression_history(agent_id: str, limit: int = 50):
    """Return recent expression readings for an agent."""
    cursor = (
        expressions_col
        .find({"agent_id": agent_id}, {"_id": 0})
        .sort("timestamp", -1)
        .limit(limit)
    )
    return list(cursor)


def get_expression_stats(agent_id: str, session_id: str | None = None):
    """Aggregate expression counts for an agent (optionally per session)."""
    match = {"agent_id": agent_id}
    if session_id:
        match["session_id"] = session_id

    pipeline = [
        {"$match": match},
        {"$group": {"_id": "$expression", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    results = list(expressions_col.aggregate(pipeline))
    return [
        {
            "expression": r["_id"],
            "display": EXPRESSION_MAP.get(r["_id"], r["_id"]),
            "count": r["count"],
        }
        for r in results
    ]


def create_session(agent_id: str):
    """Start a new monitoring session."""
    doc = {
        "agent_id":   agent_id,
        "started_at": datetime.utcnow(),
        "ended_at":   None,
        "active":     True,
    }
    result = sessions_col.insert_one(doc)
    return str(result.inserted_id)


def end_session(session_id: str):
    from bson import ObjectId
    sessions_col.update_one(
        {"_id": ObjectId(session_id)},
        {"$set": {"ended_at": datetime.utcnow(), "active": False}},
    )
