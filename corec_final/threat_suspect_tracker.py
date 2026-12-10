import os
import platform
import sys
import time
import cv2
import numpy as np

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

DEFAULT_WEAPON_CLASSES = {
    43: "Knife",
}

COCO_NAMES = {
    0: "person",
    43: "knife",
}

THREAT_NAMES = {
    0: "Pistol",
    1: "Smartphone",
    2: "Knife",
    3: "Purse",
    4: "Bill",
    5: "Card",
}

CUSTOM_WEAPON_NAMES = ["gun", "pistol", "rifle", "knife", "weapon", "blade"]
SPECIALIZED_WEAPON_CLASSES = {"pistol", "gun", "knife"}

CONFIDENCE_THRESHOLD = 0.35
WEAPON_CONFIDENCE = 0.50
COCO_WEAPON_MIN_CONF = 0.55
PROXIMITY_MARGIN = 55

COFE_CAMERA_IP = "192.168.50.87"
COFE_RTSP_TEMPLATE = "rtsp://{ip}:554/user=admin_password=tlJwpbo6_channel=0_stream={stream}&onvif=0.sdp?real_stream"
COFE_RTSP_URL = COFE_RTSP_TEMPLATE.format(ip=COFE_CAMERA_IP, stream=1)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def discover_rtsp_urls():
    """Build prioritized (url, label) candidates from fixed IP + Pi dnsmasq leases."""
    ips = [COFE_CAMERA_IP, "192.168.50.86"]
    leases_file = "/var/lib/misc/dnsmasq.leases"
    if os.path.exists(leases_file):
        try:
            with open(leases_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3 and parts[2] not in ips:
                        ips.insert(0, parts[2])
        except Exception:
            pass

    urls = []
    for ip in ips:
        urls.append((COFE_RTSP_TEMPLATE.format(ip=ip, stream=1), f"RTSP Sub-Stream ({ip})"))
        urls.append((COFE_RTSP_TEMPLATE.format(ip=ip, stream=0), f"RTSP Main Stream ({ip})"))
    return urls


def is_arm_device():
    """Return True when running on Raspberry Pi / ARM CPU."""
    return platform.machine().lower() in ("aarch64", "armv7l", "armv8l")


def resolve_model_path(stem):
    """Prefer exported NCNN directory on ARM devices if present, else fall back to .pt."""
    ncnn_dir = os.path.join(BASE_DIR, f"{stem}_ncnn_model")
    if is_arm_device() and os.path.isdir(ncnn_dir):
        return ncnn_dir
    local_pt = os.path.join(BASE_DIR, f"{stem}.pt")
    if os.path.exists(local_pt):
        return local_pt
    return f"{stem}.pt"


def _letterbox(img, new_shape=320, color=(114, 114, 114)):
    """Resize and pad image while preserving aspect ratio (matches Ultralytics preprocessing)."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0

    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


class _ONNXYOLO:
    """Lightweight YOLOv8 ONNX inference using onnxruntime (preferred) or OpenCV DNN (0 extra deps)."""

    def __init__(self, onnx_path, names, imgsz=320, iou_thresh=0.45):
        self.names = names
        self.imgsz = imgsz
        self.iou_thresh = iou_thresh
        self.ort_session = None
        self.ort_input = None
        self.dnn_net = None

        try:
            import onnxruntime as ort
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 4
            self.ort_session = ort.InferenceSession(onnx_path, sess_opts, providers=["CPUExecutionProvider"])
            self.ort_input = self.ort_session.get_inputs()[0].name
            self.engine_name = "onnxruntime"
        except Exception:
            self.dnn_net = cv2.dnn.readNetFromONNX(onnx_path)
            self.engine_name = "opencv-dnn"

    def predict(self, frame, conf_thresh=0.25):
        """Return list of (xyxy_box, conf, cls_id) in original frame coordinates."""
        h0, w0 = frame.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(frame, self.imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)

        if self.ort_session is not None:
            out = self.ort_session.run(None, {self.ort_input: blob})[0]
        else:
            self.dnn_net.setInput(blob)
            out = self.dnn_net.forward()

        # YOLOv8 ONNX output shape: (1, 4 + num_classes, num_anchors) -> transpose to (N, 4 + num_classes)
        preds = np.squeeze(out, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(preds)), cls_ids]

        keep = confs >= conf_thresh
        if not np.any(keep):
            return []

        preds = preds[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0, w0)
        y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0, h0)
        x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0, w0)
        y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0, h0)

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return []

        results = []
        for idx in np.array(indices).flatten():
            box = np.array([x1[idx], y1[idx], x2[idx], y2[idx]], dtype=np.float32)
            results.append((box, float(confs[idx]), int(cls_ids[idx])))
        return results


class _SimpleIoUTracker:
    """Minimal dependency-free IoU tracker for assigning stable person IDs in ONNX mode."""

    def __init__(self, max_age=15, iou_thresh=0.30):
        self.next_id = 1
        self.tracks = {}  # id -> {"box": xyxy, "age": int}
        self.max_age = max_age
        self.iou_thresh = iou_thresh

    @staticmethod
    def _iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    def assign(self, boxes):
        used_tracks = set()
        assigned_ids = [None] * len(boxes)

        for i, box in enumerate(boxes):
            best_tid, best_iou = None, self.iou_thresh
            for tid, tdata in self.tracks.items():
                if tid in used_tracks:
                    continue
                iou = self._iou(box, tdata["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                used_tracks.add(best_tid)
                self.tracks[best_tid] = {"box": box, "age": 0}
                assigned_ids[i] = best_tid

        for i, box in enumerate(boxes):
            if assigned_ids[i] is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"box": box, "age": 0}
                used_tracks.add(tid)
                assigned_ids[i] = tid

        stale = [tid for tid in self.tracks if tid not in used_tracks]
        for tid in stale:
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        return assigned_ids


def box_intersection_or_proximity(p_box, w_box, margin=PROXIMITY_MARGIN):
    """Check whether a weapon box intersects or sits within margin pixels of a person box."""
    px1, py1, px2, py2 = p_box
    wx1, wy1, wx2, wy2 = w_box
    exp_px1 = px1 - margin
    exp_py1 = py1 - margin
    exp_px2 = px2 + margin
    exp_py2 = py2 + margin
    ix1 = max(exp_px1, wx1)
    iy1 = max(exp_py1, wy1)
    ix2 = min(exp_px2, wx2)
    iy2 = min(exp_py2, wy2)
    if ix1 < ix2 and iy1 < iy2:
        overlap_area = (ix2 - ix1) * (iy2 - iy1)
        weapon_area = (wx2 - wx1) * (wy2 - wy1)
        return (overlap_area / max(weapon_area, 1)) > 0.25
    return False


def draw_styled_box(img, box, color, label, track_id=None, is_suspect=False):
    """Draw tactical bounding box with corner accents and label banner."""
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    thickness = 3 if is_suspect else 2
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    c_len = min(20, max((x2 - x1) // 4, 4), max((y2 - y1) // 4, 4))
    accent_thick = thickness + 2
    cv2.line(img, (x1, y1), (x1 + c_len, y1), color, accent_thick)
    cv2.line(img, (x1, y1), (x1, y1 + c_len), color, accent_thick)
    cv2.line(img, (x2, y1), (x2 - c_len, y1), color, accent_thick)
    cv2.line(img, (x2, y1), (x2, y1 + c_len), color, accent_thick)
    cv2.line(img, (x1, y2), (x1 + c_len, y2), color, accent_thick)
    cv2.line(img, (x1, y2), (x1, y2 - c_len), color, accent_thick)
    cv2.line(img, (x2, y2), (x2 - c_len, y2), color, accent_thick)
    cv2.line(img, (x2, y2), (x2, y2 - c_len), color, accent_thick)

    full_text = f"{label}"
    if track_id is not None:
        full_text += f" [ID:{track_id}]"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.50 if w <= 720 else (0.55 if not is_suspect else 0.65)
    font_thick = 2
    (tw, th), _ = cv2.getTextSize(full_text, font, font_scale, font_thick)
    ly1 = max(0, y1 - th - 8)
    ly2 = max(y1, ly1 + th + 8)
    lx2 = min(w, x1 + tw + 10)
    cv2.rectangle(img, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(img, full_text, (x1 + 5, ly2 - 5), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)


class ThreatDetector:
    """Shared YOLOv8 + specialized threat weights detector (ONNX/OpenCV-DNN on Pi, Ultralytics on PC)."""

    def __init__(self, person_conf=CONFIDENCE_THRESHOLD, weapon_conf=WEAPON_CONFIDENCE, imgsz=None, use_tracker=True):
        self.person_conf = person_conf
        self.weapon_conf = weapon_conf
        self.use_tracker = use_tracker

        env_imgsz = os.environ.get("COREC_IMGSZ")
        if imgsz is not None:
            self.imgsz = int(imgsz)
        elif env_imgsz and env_imgsz.isdigit():
            self.imgsz = int(env_imgsz)
        else:
            self.imgsz = 320 if is_arm_device() else 640

        person_onnx = os.path.join(BASE_DIR, "yolov8n.onnx")
        weapon_onnx = os.path.join(BASE_DIR, "threat_weights.onnx")
        has_onnx = os.path.exists(person_onnx) and os.path.exists(weapon_onnx)

        backend_pref = os.environ.get("COREC_BACKEND", "").strip().lower()
        prefer_onnx = (backend_pref == "onnx") or (is_arm_device() and has_onnx)

        if not prefer_onnx and backend_pref != "onnx":
            try:
                from ultralytics import YOLO
                self.backend = "ultralytics"
                person_path = resolve_model_path("yolov8n")
                weapon_path = resolve_model_path("threat_weights")
                print(f"[AI] Loading person tracker (ultralytics): {person_path} (imgsz={self.imgsz})")
                self.model = YOLO(person_path, task="detect")
                self.weapon_model = None
                if os.path.exists(weapon_path):
                    print(f"[AI] Loading weapon model (ultralytics):   {weapon_path} (imgsz={self.imgsz})")
                    self.weapon_model = YOLO(weapon_path, task="detect")
                print("[OK] Models Loaded Successfully!")
                return
            except ImportError:
                prefer_onnx = True

        if not has_onnx:
            raise FileNotFoundError(
                f"Neither ultralytics nor ONNX models ({person_onnx}, {weapon_onnx}) were found."
            )

        self.backend = "onnx"
        self.imgsz = 320
        self.iou_tracker = _SimpleIoUTracker()
        self.onnx_person = _ONNXYOLO(person_onnx, COCO_NAMES, imgsz=320)
        self.onnx_weapon = _ONNXYOLO(weapon_onnx, THREAT_NAMES, imgsz=320)
        print(f"[AI] Loaded ONNX models via {self.onnx_person.engine_name} (imgsz=320) — zero-PyTorch mode")
        print("[OK] Models Loaded Successfully!")

    def _detect_onnx(self, frame):
        persons = []
        weapons = []

        p_dets = self.onnx_person.predict(frame, conf_thresh=min(self.person_conf, self.weapon_conf))
        person_boxes = []
        for box, conf, cid in p_dets:
            if cid == 0 and conf >= self.person_conf:
                person_boxes.append(box)
                persons.append({
                    "box": box,
                    "conf": conf,
                    "id": None,
                    "is_suspect": False,
                    "linked_weapons": [],
                })
            elif cid in DEFAULT_WEAPON_CLASSES and conf >= max(self.weapon_conf, COCO_WEAPON_MIN_CONF):
                weapons.append({
                    "box": box,
                    "conf": conf,
                    "label": DEFAULT_WEAPON_CLASSES[cid],
                    "id": None,
                })

        if self.use_tracker and person_boxes:
            track_ids = self.iou_tracker.assign(person_boxes)
            for p, tid in zip(persons, track_ids):
                p["id"] = tid

        w_dets = self.onnx_weapon.predict(frame, conf_thresh=self.weapon_conf)
        for box, conf, cid in w_dets:
            w_cname = THREAT_NAMES.get(cid, str(cid)).capitalize()
            if w_cname.lower() in SPECIALIZED_WEAPON_CLASSES:
                weapons.append({
                    "box": box,
                    "conf": conf,
                    "label": w_cname,
                    "id": None,
                })

        return persons, weapons

    def _detect_ultralytics(self, frame):
        base_conf = min(self.person_conf, self.weapon_conf)
        if self.use_tracker:
            try:
                results = self.model.track(
                    frame, persist=True, verbose=False, conf=base_conf, imgsz=self.imgsz, device="cpu"
                )
            except Exception:
                self.use_tracker = False
                results = self.model(
                    frame, verbose=False, conf=base_conf, imgsz=self.imgsz, device="cpu"
                )
        else:
            results = self.model(
                frame, verbose=False, conf=base_conf, imgsz=self.imgsz, device="cpu"
            )

        persons = []
        weapons = []
        if results and len(results) > 0:
            boxes_data = results[0].boxes
            if boxes_data is not None and len(boxes_data) > 0:
                xyxy = boxes_data.xyxy.cpu().numpy()
                confs = boxes_data.conf.cpu().numpy()
                cls_ids = boxes_data.cls.cpu().numpy().astype(int)
                track_ids = boxes_data.id.cpu().numpy().astype(int) if boxes_data.id is not None else [None] * len(xyxy)
                for box, conf, cid, tid in zip(xyxy, confs, cls_ids, track_ids):
                    class_name = str(self.model.names.get(cid, cid)).lower()
                    if cid == 0 or class_name == "person":
                        if conf >= self.person_conf:
                            persons.append({
                                "box": box,
                                "conf": float(conf),
                                "id": int(tid) if tid is not None else None,
                                "is_suspect": False,
                                "linked_weapons": [],
                            })
                    elif (cid in DEFAULT_WEAPON_CLASSES or any(w in class_name for w in CUSTOM_WEAPON_NAMES)) and conf >= max(self.weapon_conf, COCO_WEAPON_MIN_CONF):
                        w_label = DEFAULT_WEAPON_CLASSES.get(cid, class_name.capitalize())
                        weapons.append({
                            "box": box,
                            "conf": float(conf),
                            "label": w_label,
                            "id": int(tid) if tid is not None else None,
                        })

        if self.weapon_model is not None:
            w_res = self.weapon_model(
                frame, verbose=False, conf=self.weapon_conf, imgsz=self.imgsz, device="cpu"
            )
            if w_res and len(w_res) > 0 and w_res[0].boxes is not None:
                for wb in w_res[0].boxes:
                    w_cname = str(self.weapon_model.names[int(wb.cls[0])]).capitalize()
                    w_cconf = float(wb.conf[0])
                    if w_cname.lower() in SPECIALIZED_WEAPON_CLASSES:
                        weapons.append({
                            "box": wb.xyxy[0].cpu().numpy(),
                            "conf": w_cconf,
                            "label": w_cname,
                            "id": None,
                        })

        return persons, weapons

    def detect(self, frame):
        """Run person + weapon inference on a BGR frame and associate weapons with suspects."""
        if self.backend == "onnx":
            persons, weapons = self._detect_onnx(frame)
        else:
            persons, weapons = self._detect_ultralytics(frame)

        suspects_count = 0
        for w in weapons:
            w_box = w["box"]
            for p in persons:
                if box_intersection_or_proximity(p["box"], w_box):
                    p["is_suspect"] = True
                    if w["label"] not in p["linked_weapons"]:
                        p["linked_weapons"].append(w["label"])
                    w["matched_person_box"] = p["box"]
                    break

        for p in persons:
            if p["is_suspect"]:
                suspects_count += 1

        return persons, weapons, suspects_count

    def annotate(self, frame, persons, weapons, suspects_count, fps=None, timestamp=None, armed_confirmed=None):
        """Draw tactical overlays, boxes, and HUD banner on frame in-place."""
        H, W = frame.shape[:2]

        for w in weapons:
            p_box = w.get("matched_person_box")
            if p_box is not None:
                w_box = w["box"]
                p_center = (int((p_box[0] + p_box[2]) / 2), int((p_box[1] + p_box[3]) / 2))
                w_center = (int((w_box[0] + w_box[2]) / 2), int((w_box[1] + w_box[3]) / 2))
                cv2.line(frame, p_center, w_center, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, w_center, 4, (0, 255, 255), -1)

        for p in persons:
            if p["is_suspect"]:
                label = f"SUSPECT: Robber (Armed: {','.join(p['linked_weapons'])})"
                draw_styled_box(frame, p["box"], (0, 0, 255), label, track_id=p["id"], is_suspect=True)
            else:
                draw_styled_box(frame, p["box"], (0, 230, 0), "NORMAL PERSON", track_id=p["id"], is_suspect=False)

        for w in weapons:
            w_label = f"WEAPON: {w['label']} ({w['conf']:.0%})"
            draw_styled_box(frame, w["box"], (0, 165, 255), w_label, is_suspect=False)

        is_alert = armed_confirmed if armed_confirmed is not None else (suspects_count > 0 or len(weapons) > 0)
        banner_h = 36 if W <= 720 else 46
        hud_bg_color = (0, 0, 180) if is_alert else (30, 30, 30)
        cv2.rectangle(frame, (0, 0), (W, banner_h), hud_bg_color, -1)

        if is_alert:
            status_text = f"[ALERT] THREAT HIGH | SUSPECTS: {suspects_count} | WEAPONS: {len(weapons)}"
        else:
            status_text = f"[NORMAL] PERSONS: {len(persons)} | NO WEAPON THREAT"

        font_scale = 0.48 if W <= 720 else 0.65
        cv2.putText(frame, status_text, (10, banner_h - 12), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

        if fps is not None:
            cv2.putText(frame, f"FPS:{fps:.1f}", (W - 95, banner_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)

        if timestamp:
            cv2.putText(frame, timestamp, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        return frame


def run_tracker(source_id=0):
    print("=" * 60)
    print("[INIT] Initializing YOLOv8 Threat & Suspect Tracking Engine...")
    print("=" * 60)
    detector = ThreatDetector()

    print(f"[VIDEO] Connecting to Video Source: {source_id} ...")
    cap = cv2.VideoCapture(source_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"[ERR] Failed to open video source: {source_id}")
        return
    print("=" * 60)
    print("[CAM] Surveillance Active. Controls:")
    print("   - Press 'q' or ESC to quit.")
    print("   - Press 's' to save screenshot.")
    print("=" * 60)
    cv2.namedWindow("Corec — Threat & Suspect Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Corec — Threat & Suspect Tracker", 1100, 680)
    fps_history = []
    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            if isinstance(source_id, str) and os.path.exists(source_id):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("[WARN] Stream empty or disconnected. Retrying...")
            time.sleep(0.1)
            continue
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 0.001)
        prev_time = curr_time
        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        persons, weapons, suspects_count = detector.detect(frame)
        detector.annotate(frame, persons, weapons, suspects_count, fps=avg_fps)

        cv2.imshow("Corec — Threat & Suspect Tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            print("\n[INFO] Exiting on user request.")
            break
        elif key == ord("s"):
            filename = f"capture_threat_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[SAVED] Screenshot saved to: {filename}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    source = 0
    if len(sys.argv) > 1:
        arg = sys.argv[1].strip()
        if arg == "2":
            source = COFE_RTSP_URL
        elif arg.isdigit():
            source = int(arg)
        else:
            source = arg
    run_tracker(source)
