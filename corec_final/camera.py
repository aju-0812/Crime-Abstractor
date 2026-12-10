"""
Corec — Crime Detection System
camera.py: Low-Latency RTSP / Webcam Surveillance Engine + Pose, Fighting & Weapon AI

Low-latency 3-thread architecture:
  1. Grabber thread : Drains RTSP / USB camera buffer continuously (keeps raw HD + stream frame)
  2. AI worker thread: Runs YOLOv8-pose + Weapon + HD ROI zoom + Fighting posture asynchronously
  3. Stream thread   : Overlays skeleton/boxes + unobstructed top banner at ~20 FPS
"""

import datetime
import os
import threading
import time
import cv2
import numpy as np

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

from threat_suspect_tracker import ThreatDetector, discover_rtsp_urls

# ── RTSP stream URLs (default fixed IP .87; also auto-discovered from dnsmasq.leases) ─
RTSP_SUB, RTSP_MAIN = discover_rtsp_urls()[0][0], discover_rtsp_urls()[1][0]

# ── Detection & streaming settings ────────────────────────────────────────────
CONFIRM_NEEDED = 2      # consecutive threat inference cycles needed before buzzer alert
WEAPON_COOLDOWN = 10    # seconds between buzzer alerts
STREAM_FPS = float(os.environ.get("COREC_STREAM_FPS", "20"))
JPEG_QUALITY = int(os.environ.get("COREC_JPEG_QUALITY", "70"))

# ── Shared global state (read by app.py) ──────────────────────────────────────
global_frame = None
global_jpeg = None
frame_seq = 0
frame_lock = threading.Lock()
_frame_cond = threading.Condition(frame_lock)

latest_threat_status = {
    "level": "CLEAR",
    "message": "System Monitoring — Normal",
    "label": "Clear",
    "confidence": 0.0,
    "timestamp": "",
}

# ── Weapon / threat alert callback (set by app.py) ────────────────────────────
weapon_alert_callback = None

# ── Internal decoupled pipeline state ─────────────────────────────────────────
_detector = None
_detector_error = None

_raw_lock = threading.Lock()
_raw_cond = threading.Condition(_raw_lock)
_latest_raw_frame = None
_latest_hd_frame = None
_raw_seq = 0
_source_name = "Starting..."

_ai_lock = threading.Lock()
_ai_state = {
    "persons": [],
    "weapons": [],
    "suspects": 0,
    "confirmed": False,
    "level": "CLEAR",
    "label": "Clear",
    "conf": 0.0,
    "msg": "Corridor Clear — No Threat",
}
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


def _publish_frame(frame, status_update=None):
    """Encode frame once to JPEG and wake up all MJPEG stream clients."""
    global global_frame, global_jpeg, frame_seq
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    jpeg_bytes = buf.tobytes() if ok else None
    with _frame_cond:
        global_frame = frame
        if jpeg_bytes is not None:
            global_jpeg = jpeg_bytes
        frame_seq += 1
        if status_update:
            latest_threat_status.update(status_update)
        _frame_cond.notify_all()


def wait_next_jpeg(last_seq, timeout=1.0):
    """Wait until a newer MJPEG frame is available (zero polling delay)."""
    with _frame_cond:
        if frame_seq == last_seq:
            _frame_cond.wait(timeout=timeout)
        if global_jpeg is not None:
            return frame_seq, global_jpeg
    ok, buf = cv2.imencode(".jpg", create_placeholder_frame(), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return last_seq, (buf.tobytes() if ok else b"")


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
            is_file = isinstance(src, str) and os.path.exists(src)
            print(f"[CAM] Connected — {label} ({frame.shape[1]}x{frame.shape[0]})")
            return cap, label, is_file
        cap.release()
    return None, None, False


def _connect_camera():
    env_source = os.environ.get("COREC_VIDEO_SOURCE", "").strip()
    if env_source:
        src = int(env_source) if env_source.isdigit() else env_source
        cap, label, is_file = _open_source(src, f"Custom ({env_source})")
        if cap is not None:
            return cap, label, is_file

    for url, label in discover_rtsp_urls():
        cap, ok_label, is_file = _open_source(url, label)
        if cap is not None:
            return cap, ok_label, is_file

    print("[CAM] RTSP failed. Trying USB webcam (0)...")
    cap, ok_label, is_file = _open_source(0, "USB Webcam")
    if cap is not None:
        return cap, ok_label, is_file

    return None, "No Source", False


def _resize_keep_aspect(img, target_w=640):
    h0, w0 = img.shape[:2]
    if w0 <= 0 or h0 <= 0:
        return img
    if w0 == target_w:
        return img
    target_h = max(2, int(round(h0 * (target_w / float(w0)))) // 2 * 2)
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _grabber_loop():
    """Dedicated reader thread: drains camera buffer immediately so latency stays near zero."""
    global _latest_raw_frame, _latest_hd_frame, _raw_seq, _source_name

    cap, source, is_file = _connect_camera()
    _source_name = source
    if cap is None:
        _publish_frame(create_placeholder_frame("Camera Offline — Check RTSP / USB"))
        return

    failures = 0
    print(f"[CORE] Low-latency grabber started on [{source}] (imgsz={_detector.imgsz if _detector else '?'})")

    while True:
        ret, raw = cap.read()
        if not ret or raw is None:
            if is_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            failures += 1
            if failures > 25:
                print("[CAM] Stream lost. Reconnecting...")
                cap.release()
                _publish_frame(create_placeholder_frame("Reconnecting to Camera..."))
                time.sleep(1.0)
                cap, source, is_file = _connect_camera()
                _source_name = source
                if cap is None:
                    time.sleep(2.0)
                    continue
                failures = 0
            time.sleep(0.02)
            continue

        failures = 0
        stream_frame = _resize_keep_aspect(raw, target_w=640)
        with _raw_cond:
            _latest_raw_frame = stream_frame
            _latest_hd_frame = raw
            _raw_seq += 1
            _raw_cond.notify_all()

        if is_file:
            time.sleep(0.033)


def _ai_loop():
    """Asynchronous AI worker: processes newest frame + HD ROIs without blocking video FPS."""
    global _confirm_count, _last_alert_t

    last_seq = 0
    while True:
        with _raw_cond:
            while _raw_seq == last_seq or _latest_raw_frame is None:
                _raw_cond.wait(timeout=0.5)
            frame = _latest_raw_frame.copy()
            hd_frame = _latest_hd_frame.copy() if _latest_hd_frame is not None else None
            last_seq = _raw_seq

        if _detector is None:
            continue

        persons, weapons, suspects = _detector.detect(frame, hd_frame=hd_frame)
        fighters = [p for p in persons if p.get("is_fighting")]

        if weapons or fighters:
            _confirm_count += 1
            if weapons:
                top_w = max(weapons, key=lambda w: w["conf"])
                print(f"[AI] WEAPON={top_w['label']} ({top_w['conf']:.0%}) | Suspects={suspects}")
            if fighters:
                reasons = ", ".join(sorted({p.get("fight_reason") or "Fight" for p in fighters}))
                print(f"[AI] FIGHTING POSTURE ({reasons}) | Count={len(fighters)}")
        else:
            _confirm_count = 0

        now_t = time.time()
        is_confirmed = _confirm_count >= CONFIRM_NEEDED
        if is_confirmed and weapons:
            top_w = max(weapons, key=lambda w: w["conf"])
            level = "ALERT"
            w_label = top_w["label"]
            w_conf = top_w["conf"]
            if suspects > 0:
                msg = f"{w_label} detected — {suspects} armed suspect(s)"
            else:
                msg = f"{w_label} detected ({w_conf:.0%})"

            if weapon_alert_callback and (now_t - _last_alert_t) > WEAPON_COOLDOWN:
                _last_alert_t = now_t
                threading.Thread(target=weapon_alert_callback, daemon=True).start()
        elif is_confirmed and fighters:
            reason = fighters[0].get("fight_reason") or "Combat"
            level = "ALERT"
            w_label = f"Fighting ({reason})"
            w_conf = max(p["conf"] for p in fighters)
            msg = f"Fighting posture detected ({reason}) — {len(fighters)} person(s)"

            if weapon_alert_callback and (now_t - _last_alert_t) > WEAPON_COOLDOWN:
                _last_alert_t = now_t
                threading.Thread(target=weapon_alert_callback, daemon=True).start()
        elif persons:
            level = "WARNING"
            w_label = "Person"
            w_conf = max(p["conf"] for p in persons)
            msg = f"Person Detected ({len(persons)}) — Posture Normal"
        else:
            level = "CLEAR"
            w_label = "Clear"
            w_conf = 0.0
            msg = "Corridor Clear — No Threat"

        with _ai_lock:
            _ai_state.update({
                "persons": persons,
                "weapons": weapons,
                "suspects": suspects,
                "confirmed": is_confirmed,
                "level": level,
                "label": w_label,
                "conf": w_conf,
                "msg": msg,
            })


def _render_loop():
    """Publishes annotated full-frame live stream smoothly at STREAM_FPS."""
    min_interval = 1.0 / max(STREAM_FPS, 1.0)
    last_seq = 0
    fps_avg = 0.0
    prev_t = time.time()

    while True:
        loop_start = time.time()
        with _raw_cond:
            if _raw_seq == last_seq:
                _raw_cond.wait(timeout=0.2)
            if _latest_raw_frame is None:
                continue
            frame = _latest_raw_frame.copy()
            last_seq = _raw_seq

        now_t = time.time()
        inst_fps = 1.0 / max(now_t - prev_t, 0.001)
        prev_t = now_t
        fps_avg = inst_fps if fps_avg == 0.0 else (0.85 * fps_avg + 0.15 * inst_fps)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with _ai_lock:
            persons = list(_ai_state["persons"])
            weapons = list(_ai_state["weapons"])
            suspects = _ai_state["suspects"]
            confirmed = _ai_state["confirmed"]
            status_update = {
                "level": _ai_state["level"],
                "message": _ai_state["msg"],
                "label": _ai_state["label"],
                "confidence": round(float(_ai_state["conf"]), 3),
                "timestamp": ts,
            }

        if _detector is not None:
            frame = _detector.annotate(
                frame,
                persons,
                weapons,
                suspects,
                fps=fps_avg,
                timestamp=f"COREC | {ts}",
                armed_confirmed=confirmed,
            )

        _publish_frame(frame, status_update=status_update)

        elapsed = time.time() - loop_start
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)


def start_surveillance():
    _publish_frame(create_placeholder_frame("Starting YOLOv8 Pose + Threat Engine..."))
    _load_models()
    if _detector is None:
        _publish_frame(create_placeholder_frame(f"Model Error: {_detector_error or 'Load failed'}"))
    threading.Thread(target=_grabber_loop, daemon=True).start()
    threading.Thread(target=_ai_loop, daemon=True).start()
    t = threading.Thread(target=_render_loop, daemon=True)
    t.start()
    return t
