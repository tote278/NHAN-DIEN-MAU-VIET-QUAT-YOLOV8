import cv2
import numpy as np
import math
import json
import time
from pathlib import Path
from ultralytics import YOLO
import torch

# =========================================================
# 0) CONFIG (BLUEBERRY - BLUE)  ✅ 1 FILE FULL + CAMERA
# =========================================================
ROOT = Path(__file__).resolve().parent

# --------- FILE SOURCE (ảnh/video/thư mục) ----------
FILE_SOURCE = r"D:\file moi\xu li anh\test123\viet-quat-1-1558.jpg"
# --------- Camera config ----------
CAM_INDEX = 0               # laptop webcam thường là 0
CAM_W, CAM_H = 1280, 720    # có thể 640x480 nếu lag

# --------- Model ----------
YOLO_WEIGHTS = Path(r"D:\file moi\xu li anh\test123\runs_train_v2\lp_detect_v23\weights\best.pt")

# YOLO params (tăng recall để không bỏ trái)
YOLO_CONF = 0.08
YOLO_IOU = 0.65
YOLO_IMGSZ = 960
YOLO_MAXDET = 300

# HSV save/load
HSV_JSON = ROOT / "tote_hsv.json"

# UI / ROI
ROI_HALF = 100
DISPLAY_SCALE = 1.0

# Mask refine
MEDIAN_K = 5
KERNEL_SIZE = 7
OPEN_ITER = 1
CLOSE_ITER = 2
DILATE_ITER = 1

USE_CLAHE_ON_V = True

# VERIFY thresholds
BLUE_RATIO_MIN = 0.02
CONF_TH = 0.50

# Verify chỉ lấy vùng giữa bbox để giảm nền lá kéo ratio tụt
VERIFY_CROP_RATIO = 0.78   # 0.70~0.85

# Split nhiều trái trong 1 bbox (đếm đúng)
SPLIT_MIN_AREA = 120       # 80~200
BOX_PAD_PX = 6

# NMS cuối
FINAL_NMS_IOU = 0.55

# GLOBAL HSV fallback: bắt trái bị YOLO miss (góc trái)
ENABLE_GLOBAL_HSV_FALLBACK = True
GLOBAL_MIN_AREA = 250
GLOBAL_AR_MIN, GLOBAL_AR_MAX = 0.40, 2.50
GLOBAL_CIRC_MIN = 0.18
GLOBAL_SOLID_MIN = 0.55

# UI toggles
SHOW_YOLO_ON_MASK = True
SHOW_YOLO_ON_RESULT = False
YOLO_TOPK_DRAW = 40

# Auto HSV
AUTO_HSV_CROP_RATIO = 0.55
AUTO_HSV_MIN_PIX = 800

# Lọc YOLO theo tên class (tắt nếu không chắc tên class)
FILTER_YOLO_BY_NAMES = False
TARGET_CLASS_NAMES = {"blue", "blueberry", "vietquat", "viet_quat", "blue_berry"}

# Real-time auto run (camera)
AUTO_RUN = False
AUTO_EVERY_N = 1          # chạy pipeline mỗi N frame (2/3 nếu máy yếu)
AUTO_TRY_AUTOHSV_ONCE = True


# =========================================================
# 1) SHAPE METRICS
# =========================================================
def circularity(contour) -> float:
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri <= 1e-6:
        return 0.0
    return 4.0 * math.pi * area / (peri * peri)


def solidity(contour) -> float:
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    area_hull = cv2.contourArea(hull)
    if area_hull <= 1e-6:
        return 0.0
    return area / area_hull


# =========================================================
# 2) DISPLAY HELPERS
# =========================================================
def add_title(img_bgr, text: str):
    out = img_bgr.copy()
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return out


def make_one_window(original_bgr, mask_any, result_bgr, scale=1.0):
    h_img, w_img = original_bgr.shape[:2]

    if mask_any is None:
        mask_bgr = np.zeros_like(original_bgr)
    else:
        if len(mask_any.shape) == 2:
            mask_bgr = cv2.cvtColor(mask_any, cv2.COLOR_GRAY2BGR)
        else:
            mask_bgr = mask_any.copy()

    mask_bgr = cv2.resize(mask_bgr, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    result_bgr = cv2.resize(result_bgr, (w_img, h_img), interpolation=cv2.INTER_LINEAR)

    a = add_title(original_bgr, "Original")
    b = add_title(mask_bgr, "Mask (ROI / YOLO debug)")
    c = add_title(result_bgr, "Result (GREEN = final)")

    triple = cv2.hconcat([a, b, c])
    triple = cv2.resize(triple, (int(triple.shape[1] * scale), int(triple.shape[0] * scale)))
    return triple


def draw_bbox(img, xyxy, color, text=None, thickness=2):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if text:
        cv2.putText(img, text, (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def clip_xyxy(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


# =========================================================
# 3) HSV
# =========================================================
def clahe_on_v(hsv_img):
    h, s, v = cv2.split(hsv_img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    return cv2.merge([h, s, v])


def compute_hsv_threshold_from_samples(samples_hsv):
    h = samples_hsv[:, 0].astype(np.int32)
    s = samples_hsv[:, 1].astype(np.int32)
    v = samples_hsv[:, 2].astype(np.int32)

    smin = int(max(0, np.percentile(s, 10) - 10))
    vmin = int(max(0, np.percentile(v, 10) - 15))

    h10 = int(np.percentile(h, 10))
    h90 = int(np.percentile(h, 90))

    H_PAD_LOW = 25
    H_PAD_HIGH = 10
    hmin = max(0, h10 - H_PAD_LOW)
    hmax = min(179, h90 + H_PAD_HIGH)

    # clamp tránh ăn green quá mạnh
    hmin = max(hmin, 80)
    hmax = min(hmax, 170)

    return [(int(hmin), int(hmax))], int(smin), int(vmin)


def build_mask_from_threshold(hsv_img, ranges_h, smin, vmin):
    mask = None
    for (hmin, hmax) in ranges_h:
        lower = np.array([hmin, smin, vmin], dtype=np.uint8)
        upper = np.array([hmax, 255, 255], dtype=np.uint8)
        m = cv2.inRange(hsv_img, lower, upper)
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


def refine_mask(mask):
    k = MEDIAN_K if MEDIAN_K % 2 == 1 else MEDIAN_K + 1
    mask = cv2.medianBlur(mask, k)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=OPEN_ITER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=CLOSE_ITER)
    if DILATE_ITER > 0:
        mask = cv2.dilate(mask, kernel, iterations=DILATE_ITER)
    return mask


# =========================================================
# 4) NMS
# =========================================================
def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-9))


def nms_final(boxes, iou_th=0.55):
    boxes = sorted(boxes, key=lambda d: float(d["final"]), reverse=True)
    kept = []
    for b in boxes:
        if all(iou_xyxy(b["xyxy"], k["xyxy"]) < iou_th for k in kept):
            kept.append(b)
    return kept


# =========================================================
# 5) VERIFY BLUE IN BBOX (crop middle)
# =========================================================
def verify_blue_in_bbox(img_bgr, ranges_h, smin, vmin, rect_xyxy):
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = map(int, rect_xyxy)
    clipped = clip_xyxy(x1, y1, x2, y2, w_img, h_img)
    if clipped is None:
        return None

    x1, y1, x2, y2 = clipped

    bw, bh = (x2 - x1 + 1), (y2 - y1 + 1)
    mx = int((1 - VERIFY_CROP_RATIO) * 0.5 * bw)
    my = int((1 - VERIFY_CROP_RATIO) * 0.5 * bh)
    cx1, cy1 = x1 + mx, y1 + my
    cx2, cy2 = x2 - mx, y2 - my
    clipped2 = clip_xyxy(cx1, cy1, cx2, cy2, w_img, h_img)
    if clipped2 is None:
        cx1, cy1, cx2, cy2 = x1, y1, x2, y2
    else:
        cx1, cy1, cx2, cy2 = clipped2

    roi = img_bgr[cy1:cy2 + 1, cx1:cx2 + 1].copy()
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    if USE_CLAHE_ON_V:
        hsv = clahe_on_v(hsv)

    mask = build_mask_from_threshold(hsv, ranges_h, smin, vmin)
    mask = refine_mask(mask)

    white = int(cv2.countNonZero(mask))
    ratio = white / max(mask.size, 1)

    hsv_conf = float(np.clip(ratio / (BLUE_RATIO_MIN + 1e-9), 0.0, 1.0))
    return {
        "mask": mask,
        "crop_xyxy": (cx1, cy1, cx2, cy2),
        "ratio": float(ratio),
        "hsv_conf": float(hsv_conf)
    }


def split_mask_to_boxes(mask, crop_xyxy, frame_w, frame_h, final_score):
    cx1, cy1, cx2, cy2 = crop_xyxy
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnts[0] if len(cnts) == 2 else cnts[1]

    out = []
    made = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < SPLIT_MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(c)

        x1 = cx1 + x - BOX_PAD_PX
        y1 = cy1 + y - BOX_PAD_PX
        x2 = cx1 + x + w + BOX_PAD_PX
        y2 = cy1 + y + h + BOX_PAD_PX

        clipped = clip_xyxy(x1, y1, x2, y2, frame_w, frame_h)
        if clipped is None:
            continue

        out.append({"xyxy": clipped, "final": float(final_score)})
        made += 1

    return out, made


# =========================================================
# 6) GLOBAL HSV FALLBACK
# =========================================================
def global_hsv_detect(img_bgr, ranges_h, smin, vmin):
    h_img, w_img = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if USE_CLAHE_ON_V:
        hsv = clahe_on_v(hsv)

    mask = build_mask_from_threshold(hsv, ranges_h, smin, vmin)
    mask = refine_mask(mask)

    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnts[0] if len(cnts) == 2 else cnts[1]

    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < GLOBAL_MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h + 1e-6)
        if ar < GLOBAL_AR_MIN or ar > GLOBAL_AR_MAX:
            continue

        circ = circularity(c)
        if circ < GLOBAL_CIRC_MIN:
            continue

        sol = solidity(c)
        if sol < GLOBAL_SOLID_MIN:
            continue

        x1 = x - BOX_PAD_PX
        y1 = y - BOX_PAD_PX
        x2 = x + w + BOX_PAD_PX
        y2 = y + h + BOX_PAD_PX
        clipped = clip_xyxy(x1, y1, x2, y2, w_img, h_img)
        if clipped is None:
            continue

        bx1, by1, bx2, by2 = clipped
        roi = mask[by1:by2 + 1, bx1:bx2 + 1]
        ratio = float(cv2.countNonZero(roi) / max(roi.size, 1))
        hsv_conf = float(np.clip(ratio / (BLUE_RATIO_MIN + 1e-9), 0.0, 1.0))
        final = float(np.clip(0.45 * hsv_conf + 0.55 * 1.0, 0.0, 1.0))

        if ratio >= BLUE_RATIO_MIN:
            out.append({"xyxy": clipped, "final": final})

    return out, mask


# =========================================================
# 7) YOLO
# =========================================================
def select_device_auto():
    try:
        return 0 if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
    except Exception:
        return "cpu"


def run_yolo(model, img_bgr):
    device = select_device_auto()
    res0 = model.predict(
        img_bgr,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        imgsz=YOLO_IMGSZ,
        max_det=YOLO_MAXDET,
        device=device,
        verbose=False
    )[0]

    dets = []
    if res0.boxes is None or len(res0.boxes) == 0:
        return dets

    names = getattr(res0, "names", None)
    for b in res0.boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        conf = float(b.conf[0].cpu().numpy())
        cls = int(b.cls[0].cpu().numpy()) if b.cls is not None else 0
        cname = str(names.get(cls, cls)) if isinstance(names, dict) else str(cls)

        if FILTER_YOLO_BY_NAMES and (cname.lower() not in TARGET_CLASS_NAMES):
            continue

        dets.append({"xyxy": (x1, y1, x2, y2), "conf": conf, "cls": cls, "name": cname})

    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets


# =========================================================
# 8) HSV SAMPLES: CLICK + AUTO
# =========================================================
samples = []
click_points = []
last_roi_rect = None
current_frame = None


def on_mouse(event, x, y, flags, param):
    global current_frame, last_roi_rect
    if event != cv2.EVENT_LBUTTONDOWN or current_frame is None:
        return

    frame = current_frame
    scale = float(param.get("scale", 1.0))

    h_img, w_img = frame.shape[:2]
    sub_w, sub_h = int(w_img * scale), int(h_img * scale)

    # click chỉ trong ô Original (bên trái)
    if x < 0 or x >= sub_w or y < 0 or y >= sub_h:
        return

    x0, y0 = int(x / scale), int(y / scale)
    rx1, ry1 = max(0, x0 - ROI_HALF), max(0, y0 - ROI_HALF)
    rx2, ry2 = min(w_img - 1, x0 + ROI_HALF), min(h_img - 1, y0 + ROI_HALF)
    last_roi_rect = (rx1, ry1, rx2, ry2)

    roi = frame[ry1:ry2 + 1, rx1:rx2 + 1]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    hh = hsv_roi[:, :, 0].reshape(-1)
    ss = hsv_roi[:, :, 1].reshape(-1)
    vv = hsv_roi[:, :, 2].reshape(-1)

    keep = (ss >= 20) & (vv >= 20)
    picked = np.stack([hh[keep], ss[keep], vv[keep]], axis=1)

    if picked.size > 0:
        samples.append(picked)
        click_points.append((x0, y0, rx1, ry1, rx2, ry2))
        print(f"[ROI CLICK] ({rx1},{ry1})-({rx2},{ry2}) | added {picked.shape[0]} hsv pixels")


def auto_hsv_from_yolo_top1(frame_bgr, yolo_dets):
    if not yolo_dets:
        return None

    x1i, y1i, x2i, y2i = map(int, yolo_dets[0]["xyxy"])
    h_img, w_img = frame_bgr.shape[:2]
    x1i, y1i = max(0, x1i), max(0, y1i)
    x2i, y2i = min(w_img - 1, x2i), min(h_img - 1, y2i)
    if x2i <= x1i or y2i <= y1i:
        return None

    bw, bh = x2i - x1i, y2i - y1i
    padx = int((1 - AUTO_HSV_CROP_RATIO) * 0.5 * bw)
    pady = int((1 - AUTO_HSV_CROP_RATIO) * 0.5 * bh)

    cx1, cy1 = x1i + padx, y1i + pady
    cx2, cy2 = x2i - padx, y2i - pady

    roi = frame_bgr[cy1:cy2 + 1, cx1:cx2 + 1]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0].reshape(-1)
    ss = hsv[:, :, 1].reshape(-1)
    vv = hsv[:, :, 2].reshape(-1)
    keep = (ss >= 20) & (vv >= 20)
    picked = np.stack([hh[keep], ss[keep], vv[keep]], axis=1)

    if picked.shape[0] < AUTO_HSV_MIN_PIX:
        return None

    return picked, (cx1, cy1, cx2, cy2)


# =========================================================
# 9) SOURCE OPENERS
# =========================================================
def resolve_source(source):
    cap = None
    img0 = None

    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được webcam index: {source}")
        return False, None, cap

    p = Path(str(source))
    if p.exists() and p.is_dir():
        exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]
        imgs = []
        for e in exts:
            imgs += sorted(p.glob(f"*{e}"))
        if not imgs:
            raise FileNotFoundError(f"Thư mục không có ảnh: {p}")
        chosen = imgs[0]
        img0 = cv2.imread(str(chosen))
        if img0 is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {chosen}")
        print("[SOURCE] directory -> picked:", chosen)
        return True, img0, None

    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]:
        img0 = cv2.imread(str(p))
        if img0 is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {p}")
        return True, img0, None

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được SOURCE: {source}")
    return False, None, cap


def open_camera(index=0):
    # Windows: CAP_DSHOW thường mở nhanh và ổn hơn (fallback nếu lỗi)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera index {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    return cap


# =========================================================
# 10) PIPELINE (A logic) — dùng chung cho phím A và AUTO_RUN
# =========================================================
def run_verify_pipeline(frame, yolo_dets, ranges_h, smin, vmin):
    H, W = frame.shape[:2]
    merged = []

    # YOLO verify + split
    for d in yolo_dets:
        yconf = float(d["conf"])
        pack = verify_blue_in_bbox(frame, ranges_h, smin, vmin, d["xyxy"])
        if pack is None:
            continue

        ratio = pack["ratio"]
        hsv_conf = pack["hsv_conf"]
        final = float(np.clip(0.55 * yconf + 0.45 * hsv_conf, 0.0, 1.0))

        if ratio >= BLUE_RATIO_MIN and final >= CONF_TH:
            boxes, made = split_mask_to_boxes(pack["mask"], pack["crop_xyxy"], W, H, final)
            if made == 0:
                merged.append({"xyxy": tuple(map(int, d["xyxy"])), "final": final})
            else:
                merged.extend(boxes)

    # GLOBAL fallback
    global_mask = None
    if ENABLE_GLOBAL_HSV_FALLBACK:
        glob_boxes, glob_mask = global_hsv_detect(frame, ranges_h, smin, vmin)
        global_mask = glob_mask
        merged.extend(glob_boxes)

    # NMS
    final_boxes = nms_final(merged, iou_th=FINAL_NMS_IOU)
    return final_boxes, global_mask, len(merged)


# =========================================================
# 11) MAIN
# =========================================================
if __name__ == "__main__":
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"Không thấy model: {YOLO_WEIGHTS}")

    yolo = YOLO(str(YOLO_WEIGHTS))
    print("YOLO weights:", YOLO_WEIGHTS)
    print("Torch:", getattr(torch, "__version__", "unknown"))
    print("Device:", select_device_auto())
    print("Model names:", getattr(yolo, "names", "unknown"))

    # Load HSV nếu có
    ranges_h, smin, vmin = None, None, None
    if HSV_JSON.exists():
        try:
            data = json.loads(HSV_JSON.read_text(encoding="utf-8"))
            ranges_h = [tuple(map(int, t)) for t in data["ranges_h"]]
            smin, vmin = int(data["smin"]), int(data["vmin"])
            print("[LOAD] tote_hsv.json:", ranges_h, "Smin=", smin, "Vmin=", vmin)
        except Exception as e:
            print("[WARN] Không load được tote_hsv.json:", e)

    # Start with FILE_SOURCE
    is_image, img0, cap = resolve_source(FILE_SOURCE)
    mode_name = "FILE"

    win = ("HYBRID VIP BLUEBERRY (CAM) | "
           "K:CAM | I:FILE | SPACE:PAUSE | G:AUTO | "
           "Y:YOLO | H:AUTO_HSV | ClickROI | C:HSV | A:VERIFY+SPLIT | "
           "P:PIPE | B/N toggles | T:GLOBAL | S save | R reset | ESC")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse, {"scale": DISPLAY_SCALE})

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    yolo_dets = []
    final_boxes = []
    count_blue = 0
    auto_roi_rect = None
    global_mask_cache = None

    paused = False
    last_frame = None

    t_prev = time.time()
    fps = 0.0
    frame_id = 0
    autohsv_done = False  # auto-run chỉ thử 1 lần nếu bật AUTO_TRY_AUTOHSV_ONCE

    while True:
        # ---------- get frame ----------
        if paused and last_frame is not None:
            frame = last_frame.copy()
        else:
            if is_image:
                frame = img0.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            last_frame = frame

        current_frame = frame
        H, W = frame.shape[:2]

        # FPS
        t_now = time.time()
        dt = t_now - t_prev
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        t_prev = t_now

        # ---------- AUTO RUN (real-time) ----------
        if AUTO_RUN and (not is_image) and (frame_id % AUTO_EVERY_N == 0):
            yolo_dets = run_yolo(yolo, frame)

            if ranges_h is None and AUTO_TRY_AUTOHSV_ONCE and (not autohsv_done):
                got = auto_hsv_from_yolo_top1(frame, yolo_dets)
                autohsv_done = True
                if got is not None:
                    picked, rect = got
                    samples.clear()
                    samples.append(picked)
                    auto_roi_rect = rect
                    last_roi_rect = rect
                    ranges_h, smin, vmin = compute_hsv_threshold_from_samples(np.vstack(samples))
                    print("[AUTO] HSV OK:", ranges_h, smin, vmin)
                else:
                    print("[AUTO] HSV fail -> click ROI + C")

            if ranges_h is not None:
                final_boxes, global_mask_cache, merged_raw = run_verify_pipeline(frame, yolo_dets, ranges_h, smin, vmin)
                count_blue = len(final_boxes)

        frame_id += 1

        # ---------- Left preview ----------
        preview = frame.copy()
        if click_points:
            (cx, cy, rx1, ry1, rx2, ry2) = click_points[-1]
            cv2.rectangle(preview, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)
            cv2.circle(preview, (cx, cy), 3, (255, 255, 0), -1)
        if auto_roi_rect is not None:
            ax1, ay1, ax2, ay2 = auto_roi_rect
            cv2.rectangle(preview, (ax1, ay1), (ax2, ay2), (255, 0, 255), 2)

        # ---------- Middle mask/debug ----------
        mask_show = np.zeros((H, W), dtype=np.uint8)
        if ranges_h is not None and last_roi_rect is not None:
            rx1, ry1, rx2, ry2 = last_roi_rect
            roi = frame[ry1:ry2 + 1, rx1:rx2 + 1]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            if USE_CLAHE_ON_V:
                hsv = clahe_on_v(hsv)
            m = build_mask_from_threshold(hsv, ranges_h, smin, vmin)
            m = refine_mask(m)
            mask_show[ry1:ry2 + 1, rx1:rx2 + 1] = m

        if global_mask_cache is not None:
            mask_show = cv2.bitwise_or(mask_show, (global_mask_cache // 2))

        mask_show_bgr = cv2.cvtColor(mask_show, cv2.COLOR_GRAY2BGR)

        if SHOW_YOLO_ON_MASK:
            for d in yolo_dets[:YOLO_TOPK_DRAW]:
                draw_bbox(mask_show_bgr, d["xyxy"], (0, 255, 255), None, 2)

        # ---------- Right result ----------
        result = frame.copy()
        if SHOW_YOLO_ON_RESULT:
            for d in yolo_dets[:YOLO_TOPK_DRAW]:
                draw_bbox(result, d["xyxy"], (0, 255, 255), None, 1)

        for fb in final_boxes:
            draw_bbox(result, fb["xyxy"], (0, 255, 0), f"BLUE {fb['final']:.2f}", 2)

        # HUD
        cv2.putText(result, f"MODE={mode_name} | COUNT={count_blue} | FPS~{fps:.1f}",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.putText(result,
                    f"Y:{len(yolo_dets)} A:{len(final_boxes)} AUTO(G)={int(AUTO_RUN)} PAUSE(SPACE)={int(paused)} GLOBAL(T)={int(ENABLE_GLOBAL_HSV_FALLBACK)}",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2)

        if ranges_h is None:
            cv2.putText(result, "Flow: Y -> (H auto HSV or click ROI) -> C -> A  |  Or press P (pipe)",
                        (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2)
        else:
            cv2.putText(result, f"HSV: H={ranges_h} Smin={smin} Vmin={vmin}",
                        (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2)

        panel = make_one_window(preview, mask_show_bgr, result, scale=DISPLAY_SCALE)
        cv2.imshow(win, panel)

        # waitKey
        key = cv2.waitKey(0 if is_image else 1) & 0xFF
        if key == 27:
            break

        # ---------- NEW: camera/file switching ----------
        if key in (ord('k'), ord('K')):
            if cap is not None:
                cap.release()
            cap = open_camera(CAM_INDEX)
            is_image = False
            img0 = None
            mode_name = f"CAM{CAM_INDEX}"
            paused = False
            autohsv_done = False
            print("[MODE] -> CAMERA", CAM_INDEX)

        if key in (ord('i'), ord('I')):
            if cap is not None:
                cap.release()
                cap = None
            is_image, img0, cap = resolve_source(FILE_SOURCE)
            mode_name = "FILE"
            paused = False
            print("[MODE] -> FILE_SOURCE")

        if key == 32:  # SPACE
            paused = not paused
            print("[PAUSE] =", paused)

        if key in (ord('g'), ord('G')):
            AUTO_RUN = not AUTO_RUN
            autohsv_done = False
            print("[AUTO_RUN] =", AUTO_RUN)

        # ---------- existing toggles ----------
        if key in (ord('b'), ord('B')):
            SHOW_YOLO_ON_MASK = not SHOW_YOLO_ON_MASK

        if key in (ord('n'), ord('N')):
            SHOW_YOLO_ON_RESULT = not SHOW_YOLO_ON_RESULT

        if key in (ord('t'), ord('T')):
            ENABLE_GLOBAL_HSV_FALLBACK = not ENABLE_GLOBAL_HSV_FALLBACK
            print("[TOGGLE] GLOBAL HSV FALLBACK =", ENABLE_GLOBAL_HSV_FALLBACK)

        if key in (ord('r'), ord('R')):
            samples.clear()
            click_points.clear()
            last_roi_rect = None
            auto_roi_rect = None
            ranges_h, smin, vmin = None, None, None
            yolo_dets.clear()
            final_boxes.clear()
            count_blue = 0
            global_mask_cache = None
            autohsv_done = False
            print("[RESET] cleared")

        if key in (ord('y'), ord('Y')):
            yolo_dets = run_yolo(yolo, frame)
            final_boxes = []
            count_blue = 0
            print(f"[YOLO] dets = {len(yolo_dets)}")

        if key in (ord('h'), ord('H')):
            got = auto_hsv_from_yolo_top1(frame, yolo_dets)
            if got is None:
                print("[AUTO HSV] fail (need YOLO first / not enough pixels)")
            else:
                picked, rect = got
                samples.clear()
                samples.append(picked)
                auto_roi_rect = rect
                last_roi_rect = rect
                ranges_h, smin, vmin = compute_hsv_threshold_from_samples(np.vstack(samples))
                print("[AUTO HSV] OK:", "H=", ranges_h, "Smin=", smin, "Vmin=", vmin)

        if key in (ord('c'), ord('C')):
            if not samples:
                print("[WARN] Chưa có mẫu HSV. Click ROI hoặc bấm H.")
            else:
                ranges_h, smin, vmin = compute_hsv_threshold_from_samples(np.vstack(samples))
                print("[HSV] computed:", "H=", ranges_h, "Smin=", smin, "Vmin=", vmin)

        # P = pipeline: YOLO -> (auto HSV nếu chưa có) -> A
        if key in (ord('p'), ord('P')):
            yolo_dets = run_yolo(yolo, frame)
            print(f"[PIPE] YOLO dets = {len(yolo_dets)}")
            if ranges_h is None:
                got = auto_hsv_from_yolo_top1(frame, yolo_dets)
                if got is None:
                    print("[PIPE] AUTO HSV fail -> hãy click ROI rồi bấm C")
                else:
                    picked, rect = got
                    samples.clear()
                    samples.append(picked)
                    auto_roi_rect = rect
                    last_roi_rect = rect
                    ranges_h, smin, vmin = compute_hsv_threshold_from_samples(np.vstack(samples))
                    print("[PIPE] AUTO HSV OK:", ranges_h, smin, vmin)
            if ranges_h is not None:
                key = ord('a')

        if key in (ord('a'), ord('A')):
            if ranges_h is None or not yolo_dets:
                print("[WARN] Cần HSV (C/H) và YOLO (Y) trước.")
                continue

            final_boxes, global_mask_cache, merged_raw = run_verify_pipeline(frame, yolo_dets, ranges_h, smin, vmin)
            count_blue = len(final_boxes)

            print(f"[A] merged={merged_raw} -> nms={count_blue} | yolo={len(yolo_dets)} | "
                  f"ratio_min={BLUE_RATIO_MIN} conf_th={CONF_TH} | GLOBAL={int(ENABLE_GLOBAL_HSV_FALLBACK)}")

        if key in (ord('s'), ord('S')):
            ts = time.strftime("%Y%m%d_%H%M%S")
            if ranges_h is not None:
                HSV_JSON.write_text(json.dumps({
                    "ranges_h": [list(map(int, t)) for t in ranges_h],
                    "smin": int(smin),
                    "vmin": int(vmin)
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                print("[SAVE] tote_hsv.json")

            cv2.imwrite(str(out_dir / f"mask_{ts}.png"), mask_show_bgr)
            cv2.imwrite(str(out_dir / f"result_blue_{ts}.png"), result)
            print("[SAVE] outputs:", out_dir)

        # ảnh tĩnh: vẫn cho bấm phím liên tục
        if is_image and key != 255:
            continue

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
