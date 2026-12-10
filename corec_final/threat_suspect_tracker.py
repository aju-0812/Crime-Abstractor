import math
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
ROI_WEAPON_CONFIDENCE = 0.44
COCO_WEAPON_MIN_CONF = 0.55
PROXIMITY_MARGIN = 55
KEYPOINT_CONF_MIN = 0.30

# COCO 17-keypoint skeleton limb connections
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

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


class _ONNXBase:
    """Shared ONNX inference loader supporting onnxruntime (fastest) or OpenCV DNN (0 extra deps)."""

    def __init__(self, onnx_path, imgsz=320, iou_thresh=0.45):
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

    def _run_raw(self, frame):
        h0, w0 = frame.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(frame, self.imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)

        if self.ort_session is not None:
            out = self.ort_session.run(None, {self.ort_input: blob})[0]
        else:
            self.dnn_net.setInput(blob)
            out = self.dnn_net.forward()

        preds = np.squeeze(out, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        return preds, scale, pad_x, pad_y, w0, h0


class _ONNXYOLO(_ONNXBase):
    """YOLOv8 detection ONNX runner."""

    def __init__(self, onnx_path, names, imgsz=320, iou_thresh=0.45):
        super().__init__(onnx_path, imgsz=imgsz, iou_thresh=iou_thresh)
        self.names = names

    def predict(self, frame, conf_thresh=0.25):
        """Return list of (xyxy_box, conf, cls_id) in original frame coordinates."""
        preds, scale, pad_x, pad_y, w0, h0 = self._run_raw(frame)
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


class _ONNXPoseYOLO(_ONNXBase):
    """YOLOv8-pose ONNX runner returning person boxes and 17 COCO keypoints."""

    def predict(self, frame, conf_thresh=0.35):
        """Return list of (xyxy_box, conf, keypoints_17x3) in original frame coordinates."""
        preds, scale, pad_x, pad_y, w0, h0 = self._run_raw(frame)
        confs = preds[:, 4]
        keep = confs >= conf_thresh
        if not np.any(keep):
            return []

        preds = preds[keep]
        confs = confs[keep]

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
            raw_kpts = preds[idx, 5:].reshape(17, 3).copy()
            raw_kpts[:, 0] = np.clip((raw_kpts[:, 0] - pad_x) / scale, 0, w0)
            raw_kpts[:, 1] = np.clip((raw_kpts[:, 1] - pad_y) / scale, 0, h0)
            results.append((box, float(confs[idx]), raw_kpts))
        return results


class _SimpleIoUTracker:
    """Minimal dependency-free IoU tracker for assigning stable person IDs."""

    def __init__(self, max_age=15, iou_thresh=0.30):
        self.next_id = 1
        self.tracks = {}
        self.max_age = max_age
        self.iou_thresh = iou_thresh

    @staticmethod
    def iou(a, b):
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
                score = self.iou(box, tdata["box"])
                if score > best_iou:
                    best_iou = score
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


def _joint_angle_deg(a, b, c):
    """Compute interior angle ABC in degrees for 2D points a, b, c."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_val = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def _sharpen_crop(crop):
    """Apply mild unsharp-mask edge boost for blurry distant crops."""
    if crop.size == 0:
        return crop
    blur = cv2.GaussianBlur(crop, (0, 0), 1.6)
    return cv2.addWeighted(crop, 1.40, blur, -0.40, 0)


def _dedup_weapons(weapons, iou_thresh=0.45):
    """Keep highest-confidence weapon box when full-frame and ROI zoom overlap."""
    ordered = sorted(weapons, key=lambda x: x["conf"], reverse=True)
    kept = []
    for w in ordered:
        duplicate = False
        for k in kept:
            if w["label"] == k["label"] and _SimpleIoUTracker.iou(w["box"], k["box"]) > iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(w)
    return kept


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


def draw_skeleton(img, kpts, is_threat=False):
    """Draw 17 COCO body joints and bone connections on a person."""
    if kpts is None or len(kpts) < 17:
        return
    bone_color = (0, 80, 255) if is_threat else (0, 255, 220)
    joint_color = (0, 220, 255) if is_threat else (80, 255, 80)

    for a, b in SKELETON_EDGES:
        if kpts[a][2] >= KEYPOINT_CONF_MIN and kpts[b][2] >= KEYPOINT_CONF_MIN:
            pt1 = (int(kpts[a][0]), int(kpts[a][1]))
            pt2 = (int(kpts[b][0]), int(kpts[b][1]))
            cv2.line(img, pt1, pt2, bone_color, 2, cv2.LINE_AA)

    for idx in range(17):
        if kpts[idx][2] >= KEYPOINT_CONF_MIN:
            pt = (int(kpts[idx][0]), int(kpts[idx][1]))
            cv2.circle(img, pt, 3, joint_color, -1, cv2.LINE_AA)


def draw_styled_box(img, box, color, label, track_id=None, is_suspect=False):
    """Draw tactical bounding box with corner accents and non-clipping label banner."""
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
    font_scale = 0.48 if w <= 720 else (0.55 if not is_suspect else 0.65)
    font_thick = 2
    (tw, th), _ = cv2.getTextSize(full_text, font, font_scale, font_thick)
    if y1 >= th + 10:
        ly1, ly2 = y1 - th - 8, y1
    else:
        ly1, ly2 = y1 + 2, min(h, y1 + th + 10)
    lx2 = min(w, x1 + tw + 10)
    cv2.rectangle(img, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(img, full_text, (x1 + 5, ly2 - 4), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)


class ThreatDetector:
    """Shared YOLOv8-pose + Weapon + Fighting Posture + Long-Distance ROI Zoom engine."""

    def __init__(self, person_conf=CONFIDENCE_THRESHOLD, weapon_conf=WEAPON_CONFIDENCE, imgsz=None, use_tracker=True):
        self.person_conf = person_conf
        self.weapon_conf = weapon_conf
        self.use_tracker = use_tracker
        self._pose_history = {}

        env_imgsz = os.environ.get("COREC_IMGSZ")
        if imgsz is not None:
            self.imgsz = int(imgsz)
        elif env_imgsz and env_imgsz.isdigit():
            self.imgsz = int(env_imgsz)
        else:
            self.imgsz = 320 if is_arm_device() else 640

        pose_onnx = os.path.join(BASE_DIR, "yolov8n-pose.onnx")
        person_onnx = os.path.join(BASE_DIR, "yolov8n.onnx")
        weapon_onnx = os.path.join(BASE_DIR, "threat_weights.onnx")
        has_onnx = (os.path.exists(pose_onnx) or os.path.exists(person_onnx)) and os.path.exists(weapon_onnx)

        backend_pref = os.environ.get("COREC_BACKEND", "").strip().lower()
        prefer_onnx = (backend_pref == "onnx") or (is_arm_device() and has_onnx)

        if not prefer_onnx and backend_pref != "onnx":
            try:
                from ultralytics import YOLO
                self.backend = "ultralytics"
                pose_pt = os.path.join(BASE_DIR, "yolov8n-pose.pt")
                if os.path.exists(pose_pt):
                    self.has_pose = True
                    print(f"[AI] Loading pose tracker (ultralytics): {pose_pt} (imgsz={self.imgsz})")
                    self.model = YOLO(pose_pt, task="pose")
                else:
                    self.has_pose = False
                    person_path = resolve_model_path("yolov8n")
                    print(f"[AI] Loading person tracker (ultralytics): {person_path} (imgsz={self.imgsz})")
                    self.model = YOLO(person_path, task="detect")

                weapon_path = resolve_model_path("threat_weights")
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
                f"Neither ultralytics nor ONNX models ({pose_onnx}, {weapon_onnx}) were found."
            )

        self.backend = "onnx"
        self.imgsz = 320
        self.iou_tracker = _SimpleIoUTracker()
        if os.path.exists(pose_onnx):
            self.has_pose = True
            self.onnx_pose = _ONNXPoseYOLO(pose_onnx, imgsz=320)
            self.onnx_person = None
            engine_name = self.onnx_pose.engine_name
        else:
            self.has_pose = False
            self.onnx_pose = None
            self.onnx_person = _ONNXYOLO(person_onnx, {0: "person", 43: "knife"}, imgsz=320)
            engine_name = self.onnx_person.engine_name

        self.onnx_weapon = _ONNXYOLO(weapon_onnx, THREAT_NAMES, imgsz=320)
        print(f"[AI] Loaded ONNX pose={self.has_pose} + weapon via {engine_name} (imgsz=320)")
        print("[OK] Models Loaded Successfully!")

    def _run_weapon_on_image(self, img, conf_thresh):
        """Run weapon detector on an image array and return [(box, conf, label)]."""
        found = []
        if self.backend == "onnx":
            for box, conf, cid in self.onnx_weapon.predict(img, conf_thresh=conf_thresh):
                w_cname = THREAT_NAMES.get(cid, str(cid)).capitalize()
                if w_cname.lower() in SPECIALIZED_WEAPON_CLASSES:
                    found.append((box, conf, w_cname))
        elif self.weapon_model is not None:
            w_res = self.weapon_model(
                img, verbose=False, conf=conf_thresh, imgsz=self.imgsz, device="cpu"
            )
            if w_res and len(w_res) > 0 and w_res[0].boxes is not None:
                for wb in w_res[0].boxes:
                    w_cname = str(self.weapon_model.names[int(wb.cls[0])]).capitalize()
                    w_cconf = float(wb.conf[0])
                    if w_cname.lower() in SPECIALIZED_WEAPON_CLASSES:
                        found.append((wb.xyxy[0].cpu().numpy(), w_cconf, w_cname))
        return found

    def _detect_distant_rois(self, frame, hd_frame, persons):
        """Zoom into distant person upper-body/hand ROIs in HD frame for crisp weapon edges."""
        if not persons:
            return []
        src = hd_frame if hd_frame is not None else frame
        fh, fw = frame.shape[:2]
        sh, sw = src.shape[:2]
        sx, sy = sw / max(fw, 1), sh / max(fh, 1)
        frame_area = max(fh * fw, 1)

        roi_weapons = []
        # Focus on up to 2 distant/mid-range persons (not already filling screen)
        candidates = [
            p for p in sorted(persons, key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]), reverse=True)
            if ((p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])) / frame_area < 0.42
        ][:2]

        for p in candidates:
            px1, py1, px2, py2 = p["box"]
            pw = max(px2 - px1, 10)
            ph = max(py2 - py1, 10)
            # Upper body + hands zone (top to 78% down), padded 22% horizontally
            rx1 = max(0, px1 - 0.22 * pw)
            ry1 = max(0, py1 - 0.08 * ph)
            rx2 = min(fw, px2 + 0.22 * pw)
            ry2 = min(fh, py1 + 0.80 * ph)

            # Expand slightly around visible wrists if available
            kpts = p.get("keypoints")
            if kpts is not None:
                for wk in (9, 10):
                    if kpts[wk][2] >= KEYPOINT_CONF_MIN:
                        wx, wy = kpts[wk][0], kpts[wk][1]
                        rx1 = min(rx1, max(0, wx - 0.25 * pw))
                        rx2 = max(rx2, min(fw, wx + 0.25 * pw))
                        ry1 = min(ry1, max(0, wy - 0.20 * ph))
                        ry2 = max(ry2, min(fh, wy + 0.20 * ph))

            hx1, hy1 = int(rx1 * sx), int(ry1 * sy)
            hx2, hy2 = int(rx2 * sx), int(ry2 * sy)
            if (hx2 - hx1) < 40 or (hy2 - hy1) < 40:
                continue

            crop = src[hy1:hy2, hx1:hx2]
            if min(crop.shape[:2]) < 300:
                crop = _sharpen_crop(crop)

            for wbox, wconf, wlabel in self._run_weapon_on_image(crop, ROI_WEAPON_CONFIDENCE):
                mapped = np.array([
                    (hx1 + wbox[0]) / sx,
                    (hy1 + wbox[1]) / sy,
                    (hx1 + wbox[2]) / sx,
                    (hy1 + wbox[3]) / sy,
                ], dtype=np.float32)
                roi_weapons.append({
                    "box": mapped,
                    "conf": float(wconf),
                    "label": wlabel,
                    "id": None,
                })

        return roi_weapons

    def _detect_fighting_postures(self, persons, frame_h):
        """Evaluate 17-joint poses + wrist velocities for fighting/assault postures."""
        now_t = time.time()
        active_ids = set()

        for idx, p in enumerate(persons):
            p["is_fighting"] = False
            p["fight_reason"] = ""
            kpts = p.get("keypoints")
            if kpts is None or len(kpts) < 17:
                continue

            tid = p["id"] if p["id"] is not None else f"idx_{idx}"
            active_ids.add(tid)

            px1, py1, px2, py2 = p["box"]
            box_h = max(py2 - py1, 20.0)

            # Estimate torso height from shoulder->hip, falling back to 42% of person height
            shoulders = [kpts[i] for i in (5, 6) if kpts[i][2] >= KEYPOINT_CONF_MIN]
            hips = [kpts[i] for i in (11, 12) if kpts[i][2] >= KEYPOINT_CONF_MIN]
            if shoulders and hips:
                sh_y = sum(s[1] for s in shoulders) / len(shoulders)
                hp_y = sum(h[1] for h in hips) / len(hips)
                torso_h = max(hp_y - sh_y, 0.25 * box_h)
            else:
                sh_y = py1 + 0.18 * box_h
                hp_y = py1 + 0.55 * box_h
                torso_h = 0.38 * box_h

            # Compute normalized wrist velocities across frames
            lw_pt = kpts[9][:2] if kpts[9][2] >= KEYPOINT_CONF_MIN else None
            rw_pt = kpts[10][:2] if kpts[10][2] >= KEYPOINT_CONF_MIN else None
            max_wrist_speed = 0.0
            prev = self._pose_history.get(tid)
            if prev is not None:
                dt = max(now_t - prev["t"], 0.05)
                if dt < 1.2:
                    if lw_pt is not None and prev["lw"] is not None:
                        dist = math.hypot(lw_pt[0] - prev["lw"][0], lw_pt[1] - prev["lw"][1])
                        max_wrist_speed = max(max_wrist_speed, (dist / torso_h) / dt)
                    if rw_pt is not None and prev["rw"] is not None:
                        dist = math.hypot(rw_pt[0] - prev["rw"][0], rw_pt[1] - prev["rw"][1])
                        max_wrist_speed = max(max_wrist_speed, (dist / torso_h) / dt)
            self._pose_history[tid] = {"t": now_t, "lw": lw_pt, "rw": rw_pt}

            # Rule 1: High kick (ankle lifted near/above hip level while standing)
            for ak in (15, 16):
                if kpts[ak][2] >= KEYPOINT_CONF_MIN and hips and box_h > 0.18 * frame_h:
                    if kpts[ak][1] <= hp_y + 0.20 * torso_h:
                        p["is_fighting"] = True
                        p["fight_reason"] = "High Kick"
                        break
            if p["is_fighting"]:
                continue

            # Rule 2: Boxer guard (BOTH wrists raised near shoulder/chest + bent elbows)
            if lw_pt is not None and rw_pt is not None:
                both_raised = (
                    lw_pt[1] <= sh_y + 0.28 * torso_h
                    and rw_pt[1] <= sh_y + 0.28 * torso_h
                )
                guard_elbows = False
                for sh_i, el_i, wr_i in ((5, 7, 9), (6, 8, 10)):
                    if all(kpts[k][2] >= KEYPOINT_CONF_MIN for k in (sh_i, el_i, wr_i)):
                        ang = _joint_angle_deg(kpts[sh_i], kpts[el_i], kpts[wr_i])
                        # Bent elbow positioned below wrist (boxer guard, not straight-up hands)
                        if ang <= 135.0 and kpts[el_i][1] > kpts[wr_i][1] + 0.08 * torso_h:
                            guard_elbows = True
                if both_raised and guard_elbows:
                    p["is_fighting"] = True
                    p["fight_reason"] = "Combat Guard"
                    continue

            # Rule 3: Fast punch thrust (extended arm at upper-body height + rapid velocity)
            if max_wrist_speed >= 2.8:
                for sh_i, wr_i in ((5, 9), (6, 10)):
                    if kpts[sh_i][2] >= KEYPOINT_CONF_MIN and kpts[wr_i][2] >= KEYPOINT_CONF_MIN:
                        reach = math.hypot(kpts[wr_i][0] - kpts[sh_i][0], kpts[wr_i][1] - kpts[sh_i][1])
                        if reach >= 0.70 * torso_h and kpts[wr_i][1] <= sh_y + 0.35 * torso_h:
                            p["is_fighting"] = True
                            p["fight_reason"] = "Punch Motion"
                            break

        # Rule 4: Two-person close combat interaction (close boxes + raised/striking wrist)
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                p1, p2 = persons[i], persons[j]
                b1, b2 = p1["box"], p2["box"]
                w_max = max(b1[2] - b1[0], b2[2] - b2[0], 1.0)
                h_gap = max(0.0, max(b1[0], b2[0]) - min(b1[2], b2[2]))
                v_overlap = min(b1[3], b2[3]) - max(b1[1], b2[1])
                if h_gap <= 0.40 * w_max and v_overlap > 0:
                    for attacker, target in ((p1, p2), (p2, p1)):
                        kpts = attacker.get("keypoints")
                        if kpts is None:
                            continue
                        ab = attacker["box"]
                        a_h = max(ab[3] - ab[1], 20.0)
                        a_sh = [kpts[k] for k in (5, 6) if kpts[k][2] >= KEYPOINT_CONF_MIN]
                        a_sh_y = (sum(s[1] for s in a_sh) / len(a_sh)) if a_sh else (ab[1] + 0.18 * a_h)
                        tb = target["box"]
                        for wk in (9, 10):
                            if kpts[wk][2] >= KEYPOINT_CONF_MIN:
                                wx, wy = kpts[wk][0], kpts[wk][1]
                                # Attacker's wrist must be raised (>= chest height) & reaching target's upper body
                                if wy <= (a_sh_y + 0.25 * a_h) and (tb[0] - 10) <= wx <= (tb[2] + 10) and tb[1] <= wy <= (tb[1] + 0.55 * (tb[3] - tb[1])):
                                    attacker["is_fighting"] = True
                                    attacker["fight_reason"] = "Close Combat"
                                    target["is_fighting"] = True
                                    target["fight_reason"] = "Close Combat"

        # Prune stale pose history
        for tid in [k for k in self._pose_history if k not in active_ids]:
            if now_t - self._pose_history[tid]["t"] > 3.0:
                del self._pose_history[tid]

    def _detect_onnx(self, frame):
        persons = []
        weapons = []

        if self.has_pose:
            p_dets = self.onnx_pose.predict(frame, conf_thresh=self.person_conf)
            person_boxes = []
            for box, conf, kpts in p_dets:
                person_boxes.append(box)
                persons.append({
                    "box": box,
                    "conf": conf,
                    "id": None,
                    "keypoints": kpts,
                    "is_suspect": False,
                    "is_fighting": False,
                    "fight_reason": "",
                    "linked_weapons": [],
                })
        else:
            p_dets = self.onnx_person.predict(frame, conf_thresh=self.person_conf)
            person_boxes = []
            for box, conf, cid in p_dets:
                if cid == 0 and conf >= self.person_conf:
                    person_boxes.append(box)
                    persons.append({
                        "box": box,
                        "conf": conf,
                        "id": None,
                        "keypoints": None,
                        "is_suspect": False,
                        "is_fighting": False,
                        "fight_reason": "",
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

        for box, conf, label in self._run_weapon_on_image(frame, self.weapon_conf):
            weapons.append({"box": box, "conf": conf, "label": label, "id": None})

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
            r0 = results[0]
            boxes_data = r0.boxes
            kpts_data = r0.keypoints.data.cpu().numpy() if (self.has_pose and r0.keypoints is not None) else None
            if boxes_data is not None and len(boxes_data) > 0:
                xyxy = boxes_data.xyxy.cpu().numpy()
                confs = boxes_data.conf.cpu().numpy()
                cls_ids = boxes_data.cls.cpu().numpy().astype(int)
                track_ids = boxes_data.id.cpu().numpy().astype(int) if boxes_data.id is not None else [None] * len(xyxy)
                for idx, (box, conf, cid, tid) in enumerate(zip(xyxy, confs, cls_ids, track_ids)):
                    class_name = str(self.model.names.get(cid, cid)).lower()
                    if cid == 0 or class_name == "person":
                        if conf >= self.person_conf:
                            kpts = kpts_data[idx] if (kpts_data is not None and idx < len(kpts_data)) else None
                            persons.append({
                                "box": box,
                                "conf": float(conf),
                                "id": int(tid) if tid is not None else None,
                                "keypoints": kpts,
                                "is_suspect": False,
                                "is_fighting": False,
                                "fight_reason": "",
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

        for box, conf, label in self._run_weapon_on_image(frame, self.weapon_conf):
            weapons.append({"box": box, "conf": conf, "label": label, "id": None})

        return persons, weapons

    def detect(self, frame, hd_frame=None):
        """Run person+pose + weapon (full + distant HD ROI zoom) + fighting detection."""
        if self.backend == "onnx":
            persons, weapons = self._detect_onnx(frame)
        else:
            persons, weapons = self._detect_ultralytics(frame)

        # Long-distance weapon edge boost via zoomed HD person-hand ROIs
        roi_weapons = self._detect_distant_rois(frame, hd_frame, persons)
        weapons = _dedup_weapons(weapons + roi_weapons)

        # Evaluate 17-joint body postures for fighting patterns
        self._detect_fighting_postures(persons, frame.shape[0])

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
        """Draw body joints skeleton, boxes, and unobstructed top status strip above the frame."""
        for p in persons:
            is_threat = p["is_suspect"] or p.get("is_fighting", False)
            draw_skeleton(frame, p.get("keypoints"), is_threat=is_threat)

        for w in weapons:
            p_box = w.get("matched_person_box")
            if p_box is not None:
                w_box = w["box"]
                p_center = (int((p_box[0] + p_box[2]) / 2), int((p_box[1] + p_box[3]) / 2))
                w_center = (int((w_box[0] + w_box[2]) / 2), int((w_box[1] + w_box[3]) / 2))
                cv2.line(frame, p_center, w_center, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, w_center, 4, (0, 255, 255), -1)

        fighters_count = 0
        for p in persons:
            if p.get("is_fighting"):
                fighters_count += 1
            if p["is_suspect"]:
                label = f"SUSPECT (Armed: {','.join(p['linked_weapons'])})"
                draw_styled_box(frame, p["box"], (0, 0, 255), label, track_id=p["id"], is_suspect=True)
            elif p.get("is_fighting"):
                reason = p.get("fight_reason") or "Aggression"
                draw_styled_box(frame, p["box"], (0, 60, 255), f"FIGHTING: {reason}", track_id=p["id"], is_suspect=True)
            else:
                draw_styled_box(frame, p["box"], (0, 210, 0), "NORMAL PERSON", track_id=p["id"], is_suspect=False)

        for w in weapons:
            w_label = f"WEAPON: {w['label']} ({w['conf']:.0%})"
            draw_styled_box(frame, w["box"], (0, 165, 255), w_label, is_suspect=False)

        H, W = frame.shape[:2]
        is_alert = armed_confirmed if armed_confirmed is not None else (suspects_count > 0 or len(weapons) > 0 or fighters_count > 0)
        banner_h = 34 if W <= 720 else 42
        hud_bg_color = (0, 0, 180) if is_alert else (24, 30, 44)

        # Prepend status bar ABOVE raw frame so 100% of camera pixels remain unobstructed
        annotated = cv2.copyMakeBorder(frame, banner_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=hud_bg_color)

        if len(weapons) > 0 or suspects_count > 0:
            status_text = f"[ALERT] THREAT HIGH | ARMED:{suspects_count} | WEAPONS:{len(weapons)}"
        elif fighters_count > 0:
            status_text = f"[ALERT] FIGHTING POSTURE DETECTED ({fighters_count})"
        else:
            status_text = f"[NORMAL] PERSONS:{len(persons)} | POSTURE OK | CLEAR"

        font_scale = 0.46 if W <= 720 else 0.60
        cv2.putText(annotated, status_text, (10, banner_h - 11), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

        right_parts = []
        if timestamp:
            right_parts.append(timestamp.split("|")[-1].strip())
        if fps is not None:
            right_parts.append(f"FPS:{fps:.1f}")
        if right_parts:
            r_txt = "  ".join(right_parts)
            (rw, _), _ = cv2.getTextSize(r_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.putText(annotated, r_txt, (max(10, W - rw - 10), banner_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

        return annotated


def run_tracker(source_id=0):
    print("=" * 60)
    print("[INIT] Initializing YOLOv8 Pose + Threat & Fighting Engine...")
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
    cv2.namedWindow("Corec — Threat & Posture Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Corec — Threat & Posture Tracker", 1100, 680)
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
        view = detector.annotate(frame, persons, weapons, suspects_count, fps=avg_fps)

        cv2.imshow("Corec — Threat & Posture Tracker", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            print("\n[INFO] Exiting on user request.")
            break
        elif key == ord("s"):
            filename = f"capture_threat_{int(time.time())}.jpg"
            cv2.imwrite(filename, view)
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
