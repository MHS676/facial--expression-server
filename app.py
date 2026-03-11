"""
Flask + SocketIO backend for Customer-Care Agent Facial Expression Monitoring.
"""

import os
import uuid
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from dotenv import load_dotenv

load_dotenv()

from models.expression import (
    save_expression,
    get_expression_history,
    get_expression_stats,
    create_session,
    end_session,
    EXPRESSION_MAP,
)
from services.expression_service import analyse_frame
from models.customer import (
    get_all_signatures,
    get_customers,
    get_customer,
    get_emotion_summary,
    get_total_count,
)
from services.face_identity_service import identify, no_face_detected, force_finalize

# ── In-memory signature cache (refreshed every 5 s)
_sig_cache: dict = {"data": [], "ts": 0.0}


def _get_db_sigs() -> list:
    import time
    now = time.time()
    if (now - _sig_cache["ts"]) > 5.0:
        try:
            _sig_cache["data"] = get_all_signatures()
        except Exception as e:
            print(f"⚠️  sig cache refresh failed: {e}")
        _sig_cache["ts"] = now
    return _sig_cache["data"]


# ── App setup ────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret")
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# In-memory active sessions  { agent_id: session_id }
active_sessions: dict[str, str] = {}


# ── REST endpoints ───────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": datetime.utcnow().isoformat()})


@app.route("/api/expressions", methods=["GET"])
def expressions_map():
    """Return the expression label → display-name map."""
    return jsonify(EXPRESSION_MAP)


@app.route("/api/session/start", methods=["POST"])
def start_session():
    data = request.json or {}
    agent_id = data.get("agent_id", f"agent-{uuid.uuid4().hex[:8]}")
    try:
        session_id = create_session(agent_id)
        active_sessions[agent_id] = session_id
    except Exception as exc:
        print(f"⚠️  DB session create failed (non-fatal): {exc}")
        session_id = f"local-{uuid.uuid4().hex[:8]}"
        active_sessions[agent_id] = session_id
    return jsonify({"agent_id": agent_id, "session_id": session_id})


@app.route("/api/session/end", methods=["POST"])
def stop_session():
    data = request.json or {}
    agent_id = data.get("agent_id")
    session_id = active_sessions.pop(agent_id, None)
    if session_id:
        end_session(session_id)

    # Force-finalize any in-progress visit so expression data is written to DB
    summary = force_finalize(agent_id) if agent_id else None
    if summary:
        _sig_cache["ts"] = 0.0
        socketio.emit("visit_ended", {
            **summary,
            "agent_id": agent_id,
            "display":  EXPRESSION_MAP.get(summary["dominant_expression"],
                                           summary["dominant_expression"]),
        })
        print(f"🚪  Visit finalized on session end [{agent_id}] → {summary['customer_id']}")

    return jsonify({"status": "ended", "session_id": session_id})


@app.route("/api/history/<agent_id>", methods=["GET"])
def history(agent_id):
    limit = request.args.get("limit", 50, type=int)
    data = get_expression_history(agent_id, limit)
    # Convert datetime objects for JSON
    for d in data:
        if "timestamp" in d:
            d["timestamp"] = d["timestamp"].isoformat()
    return jsonify(data)


@app.route("/api/stats/<agent_id>", methods=["GET"])
def stats(agent_id):
    session_id = request.args.get("session_id")
    data = get_expression_stats(agent_id, session_id)
    return jsonify(data)


@app.route("/api/analyse", methods=["POST"])
def analyse():
    """REST fallback – analyse a single frame."""
    data = request.json or {}
    frame = data.get("frame")
    agent_id = data.get("agent_id", "default-agent")
    if not frame:
        return jsonify({"error": "No frame provided"}), 400

    result = analyse_frame(frame)
    if result is None:
        return jsonify({"error": "No face detected"}), 200

    session_id = active_sessions.get(agent_id, "no-session")
    save_expression(agent_id, result["dominant"], result["confidence"], session_id)

    result["display"] = EXPRESSION_MAP.get(result["dominant"], result["dominant"])
    return jsonify(result)


# ── WebSocket events ─────────────────────────────────────────

@socketio.on("connect")
def handle_connect():
    print("🟢  Client connected")


@socketio.on("disconnect")
def handle_disconnect():
    print("🔴  Client disconnected")
    # Finalize any active visits for all agents when client disconnects
    # (prevents data loss on page refresh / tab close)
    from services.face_identity_service import _sessions
    for aid in list(_sessions.keys()):
        summary = force_finalize(aid)
        if summary:
            _sig_cache["ts"] = 0.0
            print(f"🚪  Visit finalized on disconnect [{aid}] → {summary['customer_id']}")
            socketio.emit("visit_ended", {
                **summary,
                "agent_id": aid,
                "display":  EXPRESSION_MAP.get(summary["dominant_expression"],
                                               summary["dominant_expression"]),
            })


@socketio.on("stop_monitoring")
def handle_stop_monitoring(payload):
    """Client clicked Stop – finalize any active visit immediately."""
    agent_id = payload.get("agent_id", "default-agent") if payload else "default-agent"
    summary = force_finalize(agent_id)
    if summary:
        _sig_cache["ts"] = 0.0
        emit("visit_ended", {
            **summary,
            "agent_id": agent_id,
            "display":  EXPRESSION_MAP.get(summary["dominant_expression"],
                                           summary["dominant_expression"]),
        }, broadcast=True)
        print(f"🚪  Visit finalized on stop [{agent_id}] → {summary['customer_id']}")


@socketio.on("analyse_frame")
def handle_analyse_frame(payload):
    """
    Receive a base64 frame from the browser, analyse & broadcast result.
    payload: { frame: str, agent_id: str }
    """
    frame = payload.get("frame")
    agent_id = payload.get("agent_id", "default-agent")

    if not frame:
        emit("expression_result", {"error": "No frame"})
        return

    try:
        result = analyse_frame(frame)
    except Exception as exc:
        print(f"❌  analyse_frame error: {exc}")
        emit("expression_result", {"error": str(exc), "agent_id": agent_id})
        return

    if result is None:
        # Customer may have left – check if we should finalise the visit
        summary = no_face_detected(agent_id)
        if summary:
            # Customer is gone: broadcast the completed visit summary
            emit("visit_ended", {
                **summary,
                "agent_id": agent_id,
                "display":  EXPRESSION_MAP.get(summary["dominant_expression"],
                                               summary["dominant_expression"]),
            }, broadcast=True)
            _sig_cache["ts"] = 0.0   # refresh sig cache on next frame
            print(f"🚪  Customer left [{agent_id}] → {summary['customer_id']}  overall={summary['dominant_expression']}")
        emit("expression_result", {"error": "No face detected", "agent_id": agent_id})
        return

    # ── Customer identity ─────────────────────────────────────────────────
    face_sig  = result.pop("face_sig", None)
    face_crop = result.pop("face_crop_b64", None)
    customer_id   = None
    is_new_cust   = False
    is_new_visit  = False

    if face_sig:
        try:
            db_sigs = _get_db_sigs()
            customer_id, is_new_cust, is_new_visit = identify(
                agent_id, face_sig, face_crop,
                result["dominant"], result["confidence"],
                db_sigs,
            )
            # Invalidate sig cache when a new customer was added
            if is_new_cust:
                _sig_cache["ts"] = 0.0
        except Exception as exc:
            print(f"⚠️  Customer identity error (non-fatal): {exc}")
            # Fallback: save to legacy expressions collection
            session_id = active_sessions.get(agent_id, "no-session")
            try:
                save_expression(agent_id, result["dominant"], result["confidence"], session_id)
            except Exception:
                pass
    else:
        session_id = active_sessions.get(agent_id, "no-session")
        try:
            save_expression(agent_id, result["dominant"], result["confidence"], session_id)
        except Exception as exc:
            print(f"⚠️  DB save failed (non-fatal): {exc}")

    result["agent_id"]       = agent_id
    result["display"]        = EXPRESSION_MAP.get(result["dominant"], result["dominant"])
    result["timestamp"]      = datetime.utcnow().isoformat()
    result["customer_id"]    = customer_id
    result["is_new_customer"] = is_new_cust
    result["is_new_visit"]   = is_new_visit

    print(f"😊  [{agent_id}] {result['display']}  ({result['confidence']*100:.1f}%)  → {customer_id or 'anon'}")

    emit("expression_result", result, broadcast=True)

    # Notify Profiles page
    if customer_id:
        emit("customer_detected", {
            "customer_id": customer_id,
            "expression": result["dominant"],
            "is_new": is_new_cust,
        }, broadcast=True)


# ── Customer profile routes ──────────────────────────────────

@app.route("/api/customers", methods=["GET"])
def list_customers():
    emotion = request.args.get("emotion") or None
    limit   = request.args.get("limit", 100, type=int)
    try:
        return jsonify(get_customers(emotion, limit))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/customers/summary", methods=["GET"])
def customers_summary():
    try:
        return jsonify({
            "by_emotion": get_emotion_summary(),
            "total": get_total_count(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/customers/<customer_id>", methods=["GET"])
def customer_detail(customer_id):
    try:
        doc = get_customer(customer_id)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    if not doc:
        return jsonify({"error": "Not found"}), 404
    return jsonify(doc)


@app.route("/api/customers/reset", methods=["DELETE"])
def customers_reset():
    """Drop all customer profiles – use when switching signature algorithm or clearing test data."""
    try:
        from models.customer import customers_col
        result = customers_col.delete_many({})
        _sig_cache["data"] = []
        _sig_cache["ts"]   = 0.0
        from services.face_identity_service import _sessions
        _sessions.clear()
        return jsonify({"deleted": result.deleted_count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    print(f"🚀  Server starting on http://localhost:{port}")
    # use_reloader=False prevents the debug subprocess that causes tty-suspend
    socketio.run(app, host="0.0.0.0", port=port, debug=False, use_reloader=False)
