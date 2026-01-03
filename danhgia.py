import cv2
import numpy as np
import time
import json
import math
from pathlib import Path
from ultralytics import YOLO
import torch

# =========================================================
# 0) CONFIG (CHỈNH Ở ĐÂY)
# =========================================================
DATASET_DIR = Path(r"D:\file moi\xu li anh\test123")  # folder chứa test/images + test/labels (YOLO format)
SPLIT_NAME = "test"                                   # "test" hoặc "valid"

IMAGES_DIR = DATASET_DIR / SPLIT_NAME / "images"
LABELS_DIR = DATASET_DIR / SPLIT_NAME / "labels"

YOLO_WEIGHTS = Path(r"D:\file moi\xu li anh\test123\runs_train_v2\lp_detect_v23\weights\best.pt")
HSV_JSON = Path(__file__).resolve().parent / "tote_hsv.json"

# YOLO inference
YOLO_CONF = 0.08
YOLO_IOU = 0.65
YOLO_IMGSZ = 960
YOLO_MAXDET = 300

# VERIFY thresholds (giống code chạy thật)
USE_CLAHE_ON_V = True
MEDIAN_K = 5
KERNEL_SIZE = 7
OPEN_ITER = 1
CLOSE_ITER = 2
DILATE_ITER = 1

BLUE_RATIO_MIN = 0.02
CONF_TH = 0.50
VERIFY_CROP_RATIO = 0.78

# Split để đếm đúng khi YOLO gộp nhiều trái
SPLIT_MIN_AREA = 120
BOX_PAD_PX = 6

# NMS cuối
FINAL_NMS_IOU = 0.55

# Global HSV fallback (bắt trái YOLO miss)
ENABLE_GLOBAL_HSV_FALLBACK = True
GLOBAL_MIN_AREA = 250
GLOBAL_AR_MIN, GLOBAL_AR_MAX = 0.40, 2.50
GLOBAL_CIRC_MIN = 0.18
GLOBAL_SOLID_MIN = 0.55

# GT filter: nếu dataset bạn chỉ có 1 class (blueberry) -> để None
# Nếu nhiều class và blueberry là class 0 -> set {0}
GT_CLASS_IDS = None  # ví dụ: {0}

# IoU threshold cho TP/FP/FN
IOU_TH = 0.50

# =========================================================
# 1) UTIL
# =========================================================
def select_device_auto():
    try:
        return 0 if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
    except Exception:
        return "cpu"

def clip_xyxy(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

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
# 2) SHAPE METRICS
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
# 3) HSV
# =========================================================
def clahe_on_v(hsv_img):
    h, s, v = cv2.split(hsv_img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    return cv2.merge([h, s, v])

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
# 4) YOLO
# =========================================================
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

    for b in res0.boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        conf = float(b.conf[0].cpu().numpy())
        dets.append({"xyxy": (x1, y1, x2, y2), "conf": conf})

    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets

# =========================================================
# 5) PIPELINE VERIFY + SPLIT + GLOBAL
# =========================================================
def verify_blue_in_bbox(img_bgr, ranges_h, smin, vmin, rect_xyxy):
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = rect_xyxy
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

    ratio = float(cv2.countNonZero(mask) / max(mask.size, 1))
    hsv_conf = float(np.clip(ratio / (BLUE_RATIO_MIN + 1e-9), 0.0, 1.0))
    return {"mask": mask, "crop_xyxy": (cx1, cy1, cx2, cy2), "ratio": ratio, "hsv_conf": hsv_conf}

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

    return out

def run_pipeline_one_image(frame, model, ranges_h, smin, vmin):
    H, W = frame.shape[:2]
    t0 = time.perf_counter()

    yolo_dets = run_yolo(model, frame)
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

    # Global fallback
    if ENABLE_GLOBAL_HSV_FALLBACK:
        merged.extend(global_hsv_detect(frame, ranges_h, smin, vmin))

    # NMS
    final_boxes = nms_final(merged, iou_th=FINAL_NMS_IOU)

    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000.0
    return final_boxes, latency_ms

# =========================================================
# 6) GT (YOLO labels) -> xyxy pixel
# =========================================================
def load_yolo_labels(label_path: Path, img_w: int, img_h: int):
    gts = []
    if not label_path.exists():
        return gts

    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if GT_CLASS_IDS is not None and cls not in GT_CLASS_IDS:
            continue

        xc = float(parts[1]) * img_w
        yc = float(parts[2]) * img_h
        w = float(parts[3]) * img_w
        h = float(parts[4]) * img_h

        x1 = xc - w / 2.0
        y1 = yc - h / 2.0
        x2 = xc + w / 2.0
        y2 = yc + h / 2.0

        box = clip_xyxy(x1, y1, x2, y2, img_w, img_h)
        if box is not None:
            gts.append(box)
    return gts

# =========================================================
# 7) MATCH PRED vs GT -> TP FP FN
# =========================================================
def match_detections(pred_boxes, gt_boxes, iou_th=0.5):
    """
    Greedy matching by best IoU.
    pred_boxes: list[xyxy]
    gt_boxes: list[xyxy]
    """
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return 0, 0, 0

    used_gt = set()
    tp = 0
    fp = 0

    # sort pred by score if available
    preds = pred_boxes[:]

    for p in preds:
        best_iou = 0.0
        best_j = -1
        for j, g in enumerate(gt_boxes):
            if j in used_gt:
                continue
            iou = iou_xyxy(p, g)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_th and best_j >= 0:
            tp += 1
            used_gt.add(best_j)
        else:
            fp += 1

    fn = len(gt_boxes) - len(used_gt)
    return tp, fp, fn

# =========================================================
# 8) MAIN EVAL
# =========================================================
def main():
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Không thấy images dir: {IMAGES_DIR}")
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"Không thấy weights: {YOLO_WEIGHTS}")
    if not HSV_JSON.exists():
        raise FileNotFoundError(f"Không thấy HSV json: {HSV_JSON} (hãy chạy code chính bấm S để lưu)")

    # load hsv
    data = json.loads(HSV_JSON.read_text(encoding="utf-8"))
    ranges_h = [tuple(map(int, t)) for t in data["ranges_h"]]
    smin, vmin = int(data["smin"]), int(data["vmin"])
    print("[HSV]", ranges_h, "Smin", smin, "Vmin", vmin)

    # model
    model = YOLO(str(YOLO_WEIGHTS))
    print("[MODEL]", YOLO_WEIGHTS)
    print("[DEVICE]", select_device_auto())

    # collect images
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]
    imgs = []
    for e in exts:
        imgs += sorted(IMAGES_DIR.glob(f"*{e}"))
    if not imgs:
        raise FileNotFoundError(f"Không có ảnh trong: {IMAGES_DIR}")

    # warmup
    warm = cv2.imread(str(imgs[0]))
    if warm is not None:
        _ = run_yolo(model, warm)

    TP = FP = FN = 0
    abs_err_sum = 0.0
    correct_count = 0
    latency_list = []

    for i, img_path in enumerate(imgs, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        H, W = img.shape[:2]
        label_path = LABELS_DIR / (img_path.stem + ".txt")
        gt_boxes = load_yolo_labels(label_path, W, H)

        final_boxes, latency_ms = run_pipeline_one_image(img, model, ranges_h, smin, vmin)
        latency_list.append(latency_ms)

        pred_xyxy = [b["xyxy"] for b in final_boxes]
        tp, fp, fn = match_detections(pred_xyxy, gt_boxes, iou_th=IOU_TH)

        TP += tp
        FP += fp
        FN += fn

        gt_count = len(gt_boxes)
        pred_count = len(pred_xyxy)

        abs_err_sum += abs(pred_count - gt_count)
        if pred_count == gt_count:
            correct_count += 1

        if i % 20 == 0 or i == len(imgs):
            print(f"[{i:4d}/{len(imgs)}] {img_path.name} | gt={gt_count} pred={pred_count} | "
                  f"TP={tp} FP={fp} FN={fn} | {latency_ms:.1f} ms")

    # metrics
    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    n_img = len(imgs)
    mae_count = abs_err_sum / max(n_img, 1)
    acc_count = correct_count / max(n_img, 1)

    latency_avg = float(np.mean(latency_list)) if latency_list else 0.0
    fps_avg = 1000.0 / max(latency_avg, 1e-9)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Images: {n_img}")
    print(f"TP={TP}  FP={FP}  FN={FN}  (IoU_th={IOU_TH})")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1-score  = {f1:.4f}")
    print(f"MAE_count = {mae_count:.4f}")
    print(f"Acc_count = {acc_count:.4f}  (đếm đúng tuyệt đối)")
    print(f"Latency_avg = {latency_avg:.2f} ms/image")
    print(f"FPS_avg     = {fps_avg:.2f} fps (tương đương từ latency)")
    print("=" * 60)

if __name__ == "__main__":
    main()
