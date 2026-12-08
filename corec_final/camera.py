"""
Corec — Crime Detection System
camera.py: RTSP / Webcam Surveillance Engine + YOLOv8 Threat & Suspect Tracker

Uses:
  - yolov8n.pt (or yolov8n_ncnn_model on ARM) for Person Tracking
  - threat_weights.pt (or threat_weights_ncnn_model on ARM) for Gun / Knife / Grenade detection
  - Spatial association to identify armed suspects vs normal persons
  - Feeds MJPEG stream + threat status to Flask (app.py) and fires GPIO buzzer callback
"""

import datetime
import os
import threading
import time
import cv2
import numpy as np

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

from threat_suspect_tracker import ThreatDetector, is_arm_device

# ── RTSP stream URLs ──────────────────────────────────────────────────────────
RTSP_SUB = "rtsp://192.168.50.86:554/user=admin_password=tlJwpbo6_channel=0_stream=1&onvif=0.sdp?real_stream"
RTSP_MAIN = "rtsp://192.168.50.86:554/user=admin_password=tlJwpbo6_channel=0_stream=0&onvif=0.sdp?real_stream"

# ── Detection settings ────────────────────────────────────────────────────────
CONFIRM_NEEDED = 2      # consecutive weapon inference cycles needed before buzzer alert
WEAPON_COOLDOWN = 10    # seconds between buzzer alerts
INFER_EVERY_N = int(os.environ.get("COREC_INFER_EVERY_N", "3" if is_arm_device() else "1"))

# ── Shared global state (read by app.py) ──────────────────────────────────────
global_frame = None
frame_lock = threading.Lock()
latest_threat_status = {
    "level": "CLEAR",
    "message": "System Monitoring — Normal",
    "label": "Clear",
    "confidence": 0.0,
    "timestamp": "",
}

# ── Weapon alert callback (set by app.py) ─────────────────────────────────────
weapon_alert_callback = None

# ── Internal state ────────────────────────────────────────────────────────────
_detector = None
_detector_error = None
_confirm_count = 0
_last_alert_t = 0.0


def _load_models():
    global _detector, _detector_error
    try:
        _detector = ThreatDetector()
        _detector_error = None
    except Exception as e:
        _detector = None
        _detector_error = str(e)
        print(f"[AI] Model load failed: {e}")


def create_placeholder_frame(msg="Connecting to Camera..."):
    f = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(f, "COREC SURVEILLANCE ENGINE", (130, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (59, 130, 246), 2)
    cv2.putText(f, msg[:48], (60, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(f, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (200, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 130, 150), 1)
    return f


def _open_source(src, label):
    print(f"[CAM] Trying {label} ({src})...")
    if isinstance(src, str) and src.startswith("rtsp://"):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"[CAM] Connected — {label}")
            return cap, label
        cap.release()
    return None, None


def _connect_camera():
    env_source = os.environ.get("COREC_VIDEO_SOURCE", "").strip()
    if env_source:
        src = int(env_source) if env_source.isdigit() else env_source
        cap, label = _open_source(src, f"Custom ({env_source})")
        if cap is not None:
            return cap, label

    for url, label in [(RTSP_SUB, "RTSP Sub-Stream"), (RTSP_MAIN, "RTSP Main Stream")]:
        cap, ok_label = _open_source(url, label)
        if cap is not None:
            return cap, ok_label

    print("[CAM] RTSP failed. Trying USB webcam (0)...")
    cap, ok_label = _open_source(0, "USB Webcam")
    if cap is not None:
        return cap, ok_label

    return None, "No Source"


def _surveillance_loop():
    global global_frame, latest_threat_status, _confirm_count, _last_alert_t

    with frame_lock:
        global_frame = create_placeholder_frame("Starting YOLOv8 engine...")

    if _detector is None:
        _load_models()
    if _detector is None:
        with frame_lock:
            global_frame = create_placeholder_frame(f"Model Error: {_detector_error or 'Load failed'}")
        return

    cap, source = _connect_camera()
    if cap is None:
        with frame_lock:
            global_frame = create_placeholder_frame("Camera Offline — Check RTSP / USB")
        return

    is_rtsp = "RTSP" in source
    failures = 0
    frame_idx = 0
    cached_persons = []
    cached_weapons = []
    cached_suspects = 0
    fps_avg = 0.0
    prev_t = time.time()

    print(f"[CORE] Running on [{source}] | imgsz={_detector.imgsz} | infer_every={INFER_EVERY_N} frames")

    while True:
        if is_rtsp:
            for _ in range(2):
                cap.grab()
            ret, raw = cap.retrieve()
        else:
            ret, raw = cap.read()

        if not ret or raw is None:
            failures += 1
            if failures > 25:
                print("[CAM] Stream lost. Reconnecting...")
                cap.release()
                time.sleep(1.5)
                cap, source = _connect_camera()
                is_rtsp = "RTSP" in source
                if cap is None:
                    with frame_lock:
                        global_frame = create_placeholder_frame("Reconnecting to Camera...")
                    time.sleep(2)
                    continue
                failures = 0
            time.sleep(0.05)
            continue

        failures = 0
        frame_idx += 1
        frame = cv2.resize(raw, (640, 360))
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        now_t = time.time()
        inst_fps = 1.0 / max(now_t - prev_t, 0.001)
        prev_t = now_t
        fps_avg = inst_fps if fps_avg == 0.0 else (0.85 * fps_avg + 0.15 * inst_fps)

        if frame_idx == 1 or frame_idx % INFER_EVERY_N == 0:
            cached_persons, cached_weapons, cached_suspects = _detector.detect(frame)

            if cached_weapons:
                _confirm_count += 1
                top_w = max(cached_weapons, key=lambda w: w["conf"])
                print(f"[AI] WEAPON={top_w['label']} ({top_w['conf']:.0%}) | Suspects={cached_suspects}")
            else:
                _confirm_count = 0

        is_weapon_confirmed = _confirm_count >= CONFIRM_NEEDED
        if is_weapon_confirmed and cached_weapons:
            top_w = max(cached_weapons, key=lambda w: w["conf"])
            level = "ALERT"
            w_label = top_w["label"]
            w_conf = top_w["conf"]
            if cached_suspects > 0:
                msg = f"{w_label} detected — {cached_suspects} armed suspect(s)"
            else:
                msg = f"{w_label} detected ({w_conf:.0%})"

            if weapon_alert_callback and (now_t - _last_alert_t) > WEAPON_COOLDOWN:
                _last_alert_t = now_t
                threading.Thread(target=weapon_alert_callback, daemon=True).start()
        elif cached_persons:
            level = "WARNING"
            w_label = "Person"
            w_conf = max(p["conf"] for p in cached_persons)
            msg = f"Person Detected ({len(cached_persons)})"
        else:
            level = "CLEAR"
            w_label = "Clear"
            w_conf = 0.0
            msg = "Corridor Clear — No Threat"

        _detector.annotate(
            frame,
            cached_persons,
            cached_weapons,
            cached_suspects,
            fps=fps_avg,
            timestamp=f"COREC | {ts}",
            armed_confirmed=is_weapon_confirmed,
        )

        with frame_lock:
            global_frame = frame.copy()
            latest_threat_status.update({
                "level": level,
                "message": msg,
                "label": w_label,
                "confidence": round(float(w_conf), 3),
                "timestamp": ts,
            })

        time.sleep(0.01)

    cap.release()


def start_surveillance():
    _load_models()
    t = threading.Thread(target=_surveillance_loop, daemon=True)
    t.start()
    return t
