"""
Facial-expression detection service.
OpenCV Haar cascade face detection + HSEmotion ONNX classification.
Works on Python 3.14 (no TensorFlow required).
"""

import base64
import cv2
import numpy as np

# HSEmotion idx_to_class label → our internal key
_HSE_TO_INTERNAL = {
    "Anger":    "angry",
    "Contempt": "disgust",
    "Disgust":  "disgust",
    "Fear":     "fear",
    "Happiness":"happy",
    "Neutral":  "neutral",
    "Sadness":  "sad",
    "Surprise": "surprise",
}

HAAR_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(HAAR_CASCADE)
_recognizer = None


def _get_recognizer():
    global _recognizer
    if _recognizer is None:
        from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
        _recognizer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
        print("✅  HSEmotion recognizer loaded.")
    return _recognizer


def decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def _extract_face_sig(face_bgr: np.ndarray) -> list:
    """
    Robust 2048-d L2-normalised face signature.
    CLAHE-equalised grayscale (64 bins) + HSV-Hue (64 bins) on a 4×4 spatial grid.
    Saturation intentionally DROPPED – lighting-sensitive, causes duplicate IDs.
    Total: 4×4 × (64 + 64) = 2048-d.
    Must stay in sync with face_identity_service.extract_sig().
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


def _crop_face_b64(img_bgr: np.ndarray, x: int, y: int, w: int, h: int) -> str:
    """Crop face region with padding, return base64 JPEG data-URL (200×200)."""
    pad = int(0.20 * max(w, h))
    y1 = max(0, y - pad)
    y2 = min(img_bgr.shape[0], y + h + pad)
    x1 = max(0, x - pad)
    x2 = min(img_bgr.shape[1], x + w + pad)
    face = cv2.resize(img_bgr[y1:y2, x1:x2], (200, 200))
    _, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def analyse_frame(data_url: str) -> dict | None:
    """
    Accept a base64 frame, return dominant expression + all scores.
    Returns None when no face is detected.
    """
    img = decode_base64_image(data_url)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(50, 50)
    )

    if len(faces) == 0:
        return None

    # Take the largest face
    areas = [w * h for (x, y, w, h) in faces]
    idx = int(np.argmax(areas))
    x, y, w, h = [int(v) for v in faces[idx]]

    # Crop face ROI (with padding)
    pad = int(0.15 * max(w, h))
    y1 = max(0, y - pad)
    y2 = min(img.shape[0], y + h + pad)
    x1 = max(0, x - pad)
    x2 = min(img.shape[1], x + w + pad)
    face_roi = img[y1:y2, x1:x2]

    if face_roi.size == 0:
        return None

    # ── Enhance contrast in LAB space before emotion inference ──────────────
    # Improves accuracy under varied / low lighting conditions
    lab = cv2.cvtColor(face_roi, cv2.COLOR_BGR2LAB)
    cl  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = cl.apply(lab[:, :, 0])
    face_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Run emotion classification via hsemotion_onnx
    recognizer = _get_recognizer()
    try:
        # predict_emotions returns (dominant_label_str, scores_array)
        emotion_label, scores = recognizer.predict_emotions(face_enhanced, logits=False)
    except Exception as e:
        print(f"⚠️  Emotion inference error: {e}")
        return None

    # Build per-emotion probability dict
    emotions: dict[str, float] = {}
    for i, prob in enumerate(scores):
        hse_label = recognizer.idx_to_class.get(i, "neutral")
        internal = _HSE_TO_INTERNAL.get(hse_label, "neutral")
        emotions[internal] = max(emotions.get(internal, 0.0), float(prob))

    dominant = max(emotions, key=emotions.get)
    confidence = emotions[dominant]

    return {
        "dominant":      dominant,
        "confidence":    round(confidence, 4),
        "all_scores":    {k: round(v, 4) for k, v in emotions.items()},
        "face_box":      [x, y, w, h],
        "face_sig":      _extract_face_sig(face_roi),
        "face_crop_b64": _crop_face_b64(img, x, y, w, h),
    }
