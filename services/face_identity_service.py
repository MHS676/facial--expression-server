"""
Customer face identity service.
Matches new faces to existing customer profiles using histogram-based signatures.
No internet required – pure OpenCV.

Architecture: expressions are written to DB on EVERY detected frame via bump_expression()
(single $inc, no extra read). _finalize_visit() only recalculates dominant_expression
at the end of a visit. This guarantees no data loss on Stop/crash/disconnect.
"""

import time
import cv2
import numpy as np

MATCH_THRESHOLD  = 0.50   # lowered: same person under different lighting/angle scores ~0.55–0.70
CACHE_TTL        = 6.0    # seconds – re-match against DB every 6s; must be > frame interval (2s)
VISIT_TIMEOUT    = 60.0   # seconds – new visit only after 1-min absence
FINALIZE_TIMEOUT = 10.0   # seconds – finalise after 10s of no face (prevents brief occlusions)

# Per-agent in-memory session:
# { agent_id: { cid, ts, is_new, no_face_since:float|None } }
_sessions: dict[str, dict] = {}


# ── Signature helpers ──────────────────────────────────────────────────────────

def extract_sig(face_bgr: np.ndarray) -> list:
    """
    Robust 2048-d L2-normalised face signature.
    CLAHE-equalised grayscale (64 bins) + HSV-Hue (64 bins) on a 4×4 spatial grid.
    Saturation intentionally DROPPED – it shifts with ambient lighting and causes
    the same person to receive different IDs across sessions.
    Total: 4×4 × (64 + 64) = 2048-d.
    Must stay in sync with expression_service._extract_face_sig().
    """
    face    = cv2.resize(face_bgr, (64, 64))
    gray    = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray_eq = clahe.apply(gray)
    hsv     = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    hue     = hsv[:, :, 0]   # 0–179, lighting-independent

    cell  = 16
    hists = []
    for r in range(4):
        for c in range(4):
            rs, re = r * cell, (r + 1) * cell
            cs, ce = c * cell, (c + 1) * cell
            hg = cv2.calcHist([gray_eq[rs:re, cs:ce]], [0], None, [64], [0, 256])
            hh = cv2.calcHist([hue[rs:re, cs:ce]],     [0], None, [64], [0, 180])
            cv2.normalize(hg, hg)
            cv2.normalize(hh, hh)
            hists.extend([hg.flatten(), hh.flatten()])

    sig  = np.concatenate(hists).astype(np.float32)
    norm = np.linalg.norm(sig)
    return (sig / (norm + 1e-7)).tolist()


def best_match(new_sig: list, stored: list) -> tuple[str | None, float]:
    """Return (customer_id | None, best_score) among stored signatures."""
    best_score, best_id = 0.0, None
    a = np.array(new_sig, dtype=np.float32)
    for cust in stored:
        s = cust.get("face_signature")
        if not s:
            continue
        score = float(np.dot(a, np.array(s, dtype=np.float32)))
        if score > best_score:
            best_score, best_id = score, cust["customer_id"]
    return (best_id if best_score >= MATCH_THRESHOLD else None), best_score


# ── Main identify function ─────────────────────────────────────────────────────

def identify(
    agent_id: str,
    face_sig: list,
    face_b64: str,
    expression: str,
    confidence: float,
    db_sigs: list,
) -> tuple[str, bool, bool]:
    """
    Identify or create a customer for the detected face.
    Writes the expression reading to DB immediately on every frame (bump_expression).
    Returns (customer_id, is_new_customer, is_new_visit).
    """
    from models.customer import create_customer, increment_visit, bump_expression

    now = time.time()
    sess = _sessions.get(agent_id)

    # ── Fast path: face still in frame, session cache still valid ─────────────
    if sess and (now - sess["ts"]) < CACHE_TTL:
        sess["ts"] = now
        sess["no_face_since"] = None
        # Update in-memory visit_counts and compute current dominant (no DB read)
        counts = sess.setdefault("visit_counts", {})
        counts[expression] = counts.get(expression, 0) + 1
        current_dominant = max(counts, key=counts.get)
        try:
            bump_expression(sess["cid"], expression, current_dominant)
        except Exception as e:
            print(f"⚠️  bump_expression failed: {e}")
        return sess["cid"], False, False

    # ── Slow path: new face or cache expired → match against DB ───────────────
    cid, score = best_match(face_sig, db_sigs)
    is_new   = False
    is_visit = False

    try:
        if cid:
            prev_cid = sess.get("cid") if sess else None
            long_gap = not sess or (now - sess.get("ts", 0)) > VISIT_TIMEOUT
            if cid != prev_cid or long_gap:
                increment_visit(cid)
                is_visit = True
        else:
            # Brand-new customer – create profile (starts with 0 readings)
            cid = create_customer(face_sig, face_b64, expression, confidence)
            is_new = True
    except Exception as e:
        print(f"⚠️  Customer DB operation failed (non-fatal): {e}")
        if not cid:
            import uuid
            cid = f"LOCAL-{uuid.uuid4().hex[:6].upper()}"

    # Write this first expression reading to DB immediately
    try:
        bump_expression(cid, expression, expression)  # first frame: dominant = itself
    except Exception as e:
        print(f"⚠️  bump_expression (slow path) failed: {e}")

    _sessions[agent_id] = {
        "cid": cid,
        "ts": now,
        "is_new": is_new,
        "visit_counts": {expression: 1},   # seed accumulator for inline dominant calc
        "no_face_since": None,
    }
    return cid, is_new, is_visit


# ── Visit finalization ─────────────────────────────────────────────────────────

def no_face_detected(agent_id: str) -> dict | None:
    """
    Call every time the camera sees NO face for this agent.
    Returns a summary dict when the customer has been gone long enough,
    otherwise returns None.
    """
    sess = _sessions.get(agent_id)
    if not sess:
        return None

    now = time.time()
    if sess.get("no_face_since") is None:
        sess["no_face_since"] = now   # start the disappearance clock
        return None

    if (now - sess["no_face_since"]) >= FINALIZE_TIMEOUT:
        return _finalize_visit(agent_id)

    return None


def _finalize_visit(agent_id: str) -> dict | None:
    """
    Called when a customer leaves the camera.
    Expression counts are already in DB (written per-frame by bump_expression).
    This just recalculates the dominant_expression from current totals and
    returns the visit summary for the visit_ended socket event.
    """
    from models.customer import recalc_dominant

    sess = _sessions.pop(agent_id, None)
    if not sess:
        return None

    cid = sess["cid"]

    try:
        summary = recalc_dominant(cid)
    except Exception as e:
        print(f"⚠️  recalc_dominant failed: {e}")
        summary = None

    if not summary:
        return None

    print(f"✅  Visit ended [{cid}]  overall → {summary['dominant_expression']}  total={summary['total']}")
    return {
        "customer_id":         cid,
        "dominant_expression": summary["dominant_expression"],
        "total":               summary["total"],
    }


def force_finalize(agent_id: str) -> dict | None:
    """
    Force-finalize the visit for a specific agent, regardless of timers.
    Called when monitoring stops, session ends, or socket disconnects.
    """
    if agent_id not in _sessions:
        return None
    return _finalize_visit(agent_id)


def force_finalize_all() -> list[dict]:
    """
    Force-finalize ALL active sessions (e.g. on server shutdown).
    Returns list of summary dicts.
    """
    results = []
    for aid in list(_sessions.keys()):
        summary = _finalize_visit(aid)
        if summary:
            results.append({**summary, "agent_id": aid})
    return results
