"""
Corec — Pi Standalone YOLOv8 Weapon & Suspect Detection
Runs on Raspberry Pi 4B (HDMI GUI or headless SSH mode).

Uses:
  - yolov8n.pt + threat_weights.pt (via ThreatDetector)
  - GPIO27 active buzzer on confirmed weapon detection
"""

import datetime
import os
import sys
import threading
import time
import cv2

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

from threat_suspect_tracker import ThreatDetector, discover_rtsp_urls, is_arm_device

RTSP_SUB, RTSP_MAIN = discover_rtsp_urls()[0][0], discover_rtsp_urls()[1][0]

CONFIRM_NEEDED = 2
WEAPON_COOLDOWN = 10
INFER_EVERY_N = int(os.environ.get("COREC_INFER_EVERY_N", "2" if is_arm_device() else "1"))

_last_buzz = 0.0


def buzz_weapon():
    """Fire 3-pulse GPIO27 alarm on confirmed threat."""
    global _last_buzz
    if time.time() - _last_buzz < WEAPON_COOLDOWN:
        return
    _last_buzz = time.time()
    try:
        import RPi.GPIO as GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(27, GPIO.OUT)
        for on_t, off_t in [(0.35, 0.25), (0.35, 0.25), (0.35, 1.0)]:
            GPIO.output(27, GPIO.HIGH)
            time.sleep(on_t)
            GPIO.output(27, GPIO.LOW)
            time.sleep(off_t)
    except Exception as e:
        print(f"[BUZZ] {e}")


def connect_camera(preferred=None):
    candidates = []
    if preferred is not None:
        candidates.append((preferred, f"Source ({preferred})"))
    candidates.extend(discover_rtsp_urls())
    candidates.append((0, "USB Webcam"))

    for src, name in candidates:
        print(f"[CAM] Trying {name}...")
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if isinstance(src, str) and src.startswith("rtsp://") else cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            ret, f = cap.read()
            if ret and f is not None:
                print(f"[CAM] Connected — {name}")
                return cap, name
            cap.release()
    return None, "None"


def main():
    headless = ("--headless" in sys.argv) or (sys.platform != "win32" and not os.environ.get("DISPLAY"))
    source_arg = None
    for arg in sys.argv[1:]:
        if arg == "--headless":
            continue
        source_arg = RTSP_SUB if arg == "2" else (int(arg) if arg.isdigit() else arg)
        break

    detector = ThreatDetector()
    cap, cam_name = connect_camera(source_arg)
    if cap is None:
        print("[ERROR] No camera available. Exiting.")
        return

    is_rtsp = "RTSP" in cam_name
    show_gui = not headless
    if show_gui:
        try:
            cv2.namedWindow("Corec — Pi Threat Detection", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Corec — Pi Threat Detection", 860, 500)
            print("[INFO] Window opening... Press Q to quit.")
        except Exception as e:
            print(f"[INFO] Display unavailable ({e}); switching to headless mode.")
            show_gui = False
    else:
        print("[INFO] Running in headless console mode (Ctrl+C to stop).")

    frame_idx = 0
    confirm_count = 0
    cached_persons = []
    cached_weapons = []
    cached_suspects = 0
    prev_t = time.time()

    try:
        while True:
            if is_rtsp:
                for _ in range(2):
                    cap.grab()
                ret, frame = cap.retrieve()
            else:
                ret, frame = cap.read()

            if not ret or frame is None:
                print("[CAM] Frame lost. Reconnecting...")
                cap.release()
                time.sleep(1)
                cap, cam_name = connect_camera(source_arg)
                if cap is None:
                    break
                is_rtsp = "RTSP" in cam_name
                continue

            frame_idx += 1
            frame = cv2.resize(frame, (640, 360))
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            now_t = time.time()
            fps = 1.0 / max(now_t - prev_t, 0.001)
            prev_t = now_t

            if frame_idx == 1 or frame_idx % INFER_EVERY_N == 0:
                cached_persons, cached_weapons, cached_suspects = detector.detect(frame)
                has_fighting = any(p.get("is_fighting") for p in cached_persons)
                if cached_weapons or has_fighting:
                    confirm_count += 1
                    if cached_weapons:
                        top_w = max(cached_weapons, key=lambda w: w["conf"])
                        print(f"[{ts}] [AI] {top_w['label']} {top_w['conf']:.0%} | Suspects={cached_suspects}")
                    if has_fighting:
                        print(f"[{ts}] [AI] FIGHTING POSTURE DETECTED")
                else:
                    confirm_count = 0

            confirmed = confirm_count >= CONFIRM_NEEDED
            if confirmed:
                threading.Thread(target=buzz_weapon, daemon=True).start()

            if show_gui:
                view = detector.annotate(
                    frame,
                    cached_persons,
                    cached_weapons,
                    cached_suspects,
                    fps=fps,
                    timestamp=f"COREC | {ts}",
                    armed_confirmed=confirmed,
                )
                cv2.imshow("Corec — Pi Threat Detection", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Quit.")
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        cap.release()
        if show_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
