import os
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ==============================
# PATHS – your setup
# ==============================
MODEL_PATH = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\models\person_and_bib.pt"

INPUT_DIR = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\test_data"
OUTPUT_DIR = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\test_data\new_output"

# ==============================
# SETTINGS
# ==============================
BIB_CLASS_ID = 1

YOLO_CONF = 0.4
YOLO_IOU = 0.45

MIN_SCORE = 0.5
FONT_SCALE = 0.8
FONT_THICKNESS = 2

# 🔥 SMART RESIZE SETTING
MAX_SIDE = 1280   # max width or height after resize


# ==============================
# UTILS
# ==============================
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def smart_resize(image: np.ndarray, max_side: int = MAX_SIDE):
    """
    Resize image based on portrait / landscape while keeping aspect ratio.
    Returns resized image and scale factor.
    """
    h, w = image.shape[:2]

    # No resize needed
    if max(h, w) <= max_side:
        return image, 1.0

    if w >= h:
        scale = max_side / w
    else:
        scale = max_side / h

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


# ==============================
# MODELS
# ==============================
def init_models():
    print("[INFO] Loading YOLO model...")
    yolo_model = YOLO(MODEL_PATH)

    print("[INFO] Initializing PaddleOCR pipeline (GPU)...")
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="gpu:0",
    )
    return yolo_model, ocr


# ==============================
# OCR
# ==============================
def run_ocr_on_crop(ocr, crop: np.ndarray):
    results = ocr.predict(crop)
    if not results:
        return [], [], []

    res = results[0]
    res_json = res.json.get("res", {})

    return (
        res_json.get("rec_texts", []) or [],
        res_json.get("rec_scores", []) or [],
        res_json.get("rec_polys", []) or [],
    )


# ==============================
# IMAGE PROCESSING
# ==============================
def process_image(yolo_model, ocr, img_path: Path, output_dir: Path):
    print(f"[INFO] Processing: {img_path.name}")
    image_orig = cv2.imread(str(img_path))
    if image_orig is None:
        print(f"[WARN] Could not read image: {img_path}")
        return

    # ✅ SMART RESIZE
    image, scale = smart_resize(image_orig)

    h, w = image.shape[:2]

    # ---------------- YOLO ----------------
    yolo_results = yolo_model.predict(
        source=image,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        imgsz=1280,
        verbose=False
    )

    if not yolo_results or yolo_results[0].boxes is None:
        cv2.imwrite(str(output_dir / img_path.name), image)
        return

    det = yolo_results[0]
    has_any_bib = False

    for box in det.boxes:
        cls_id = int(box.cls[0])
        if cls_id != BIB_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        bib_crop = image[y1:y2, x1:x2]
        if bib_crop.size == 0:
            continue

        has_any_bib = True

        rec_texts, rec_scores, rec_polys = run_ocr_on_crop(ocr, bib_crop)

        for i, text in enumerate(rec_texts):
            if i >= len(rec_scores) or i >= len(rec_polys):
                continue
            if rec_scores[i] < MIN_SCORE:
                continue
            if not any(c.isdigit() for c in text):
                continue

            bib_text = "".join(c for c in text if c.isdigit())
            if not bib_text:
                continue

            # map crop poly → resized image coords
            poly = rec_polys[i]
            poly_global = [[p[0] + x1, p[1] + y1] for p in poly]
            pts = np.array(poly_global, np.int32).reshape((-1, 1, 2))

            cv2.polylines(image, [pts], True, (0, 255, 0), 2)

            x_min = min(p[0] for p in poly_global)
            y_min = min(p[1] for p in poly_global)

            cv2.putText(
                image,
                bib_text,
                (int(x_min), max(0, int(y_min) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 0, 255),
                FONT_THICKNESS,
            )

    # ✅ SAVE (resized + annotated)
    cv2.imwrite(str(output_dir / img_path.name), image)

    if not has_any_bib:
        print(f"[INFO] No bibs detected: {img_path.name}")


# ==============================
# MAIN
# ==============================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    start_time = time.time()

    yolo_model, ocr = init_models()

    image_files = [
        p for p in Path(INPUT_DIR).iterdir()
        if p.is_file() and is_image_file(p)
    ]

    print(f"[INFO] Found {len(image_files)} images")

    for img_path in image_files:
        process_image(yolo_model, ocr, img_path, Path(OUTPUT_DIR))

    total_time = time.time() - start_time
    mins = int(total_time // 60)
    secs = total_time % 60

    print("[DONE] All images processed.")
    print(f"[TIME] Total time: {mins} min {secs:.2f} sec")
    print(f"[TIME] Avg per image: {total_time / len(image_files):.2f} sec")


if __name__ == "__main__":
    main()
