import os
from pathlib import Path
import cv2
import math
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
import mysql.connector
from mysql.connector import Error
import logging

# Disable PaddleOCR logging via standard logging module
logging.getLogger("ppocr").setLevel(logging.ERROR)

# ==============================
# DATABASE CONFIGURATION
# ==============================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',          # Change to your MySQL username
    'password': 'password',  # Change to your MySQL password
    'database': 'race_timing_db' # Name of the DB to create/use
}

# ==============================
# PATHS
# ==============================
MODEL_PATH = r"models\person_and_bib.engine"
INPUT_DIR = r"test_data"
OUTPUT_DIR = r"output"

# ==============================
# SETTINGS
# ==============================
BIB_CLASS_ID = 1
YOLO_CONF = 0.4
YOLO_IOU = 0.45
MIN_SCORE = 0.5
FONT_SCALE = 0.8
FONT_THICKNESS = 2
MIN_DIGITS = 5  # Minimum length constraint

# OPTIMIZATION SETTINGS
TARGET_WIDTH = 1600  

def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

# ==============================
# DATABASE FUNCTIONS
# ==============================
def create_server_connection():
    """Connect to MySQL Server (no specific DB selected yet)"""
    connection = None
    try:
        connection = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
    except Error as e:
        # Keep critical errors visible
        print(f"[ERROR] Could not connect to MySQL Server: {e}")
    return connection

def create_db_connection():
    """Connect specifically to the race database"""
    connection = None
    try:
        connection = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            database=DB_CONFIG['database']
        )
    except Error as e:
        print(f"[ERROR] Could not connect to Database: {e}")
    return connection

def init_database():
    """Creates Database and Table if they don't exist"""
    # Silent init unless error
    
    # 1. Connect to Server and Create DB
    conn = create_server_connection()
    if conn is None:
        return False
    
    cursor = conn.cursor()
    try:
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
    except Error as e:
        print(f"[ERROR] Failed creating DB: {e}")
        return False
    finally:
        cursor.close()
        conn.close()

    # 2. Connect to DB and Create Table
    conn = create_db_connection()
    if conn is None:
        return False
        
    cursor = conn.cursor()
    create_table_query = """
    CREATE TABLE IF NOT EXISTS bib_detections (
        id INT AUTO_INCREMENT PRIMARY KEY,
        bib_number VARCHAR(50) NOT NULL,
        original_image_path VARCHAR(500) NOT NULL
    )
    """
    try:
        cursor.execute(create_table_query)
        conn.commit()
    except Error as e:
        print(f"[ERROR] Failed creating table: {e}")
        return False
    finally:
        cursor.close()
        conn.close()
        
    return True

def get_processed_images():
    """Returns a set of image paths that are already in the database"""
    processed = set()
    conn = create_db_connection()
    if conn is None:
        return processed
    
    cursor = conn.cursor()
    try:
        # We select distinct paths so we don't process the same image again
        cursor.execute("SELECT DISTINCT original_image_path FROM bib_detections")
        rows = cursor.fetchall()
        for row in rows:
            processed.add(row[0]) # Add path string to set
    except Error as e:
        print(f"[ERROR] Could not fetch history: {e}")
    finally:
        cursor.close()
        conn.close()
        
    return processed

def save_to_db(bib_number, image_path):
    """Inserts a single record into the database"""
    conn = create_db_connection()
    if conn is None:
        return

    cursor = conn.cursor()
    query = "INSERT INTO bib_detections (bib_number, original_image_path) VALUES (%s, %s)"
    vals = (bib_number, str(image_path))
    
    try:
        cursor.execute(query, vals)
        conn.commit()
        # Silent success
    except Error as e:
        print(f"[DB ERROR] Could not save: {e}")
    finally:
        cursor.close()
        conn.close()

# ==============================
# AI PIPELINE
# ==============================
def init_models():
    # Silent model loading
    yolo_model = YOLO(MODEL_PATH)

    # REMOVED show_log=False as it causes errors in some versions
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="gpu:0"
    )
    return yolo_model, ocr

def run_ocr_on_crop(ocr, crop: np.ndarray):
    results = ocr.predict(crop)
    if not results:
        return [], [], []
    res = results[0]
    res_json = res.json.get("res", {})
    return res_json.get("rec_texts", []) or [], \
           res_json.get("rec_scores", []) or [], \
           res_json.get("rec_polys", []) or []

def process_image(yolo_model, ocr, img_path: Path, output_dir: Path):
    # Removed starting print
    image = cv2.imread(str(img_path))
    if image is None:
        # Keep warning if file is corrupt
        print(f"[WARN] Could not read image: {img_path}")
        return

    h, w = image.shape[:2]

    # --- OPTIMIZATION: RESIZE IMAGE ---
    if w > TARGET_WIDTH:
        scale = TARGET_WIDTH / w
        new_w = TARGET_WIDTH
        new_h = int(h * scale)
        image = cv2.resize(image, (new_w, new_h))
        h, w = new_h, new_w

    # YOLO Inference
    yolo_results = yolo_model.predict(
        source=image, 
        conf=YOLO_CONF, 
        iou=YOLO_IOU, 
        imgsz=1024, 
        verbose=False # Silence YOLO
    )

    if not yolo_results or not yolo_results[0].boxes:
        cv2.imwrite(str(output_dir / img_path.name), image)
        print(f"{img_path.name} processed")
        return

    det = yolo_results[0]
    
    # Store detected bibs for this image to prevent duplicates
    # Format: {'text': '12345', 'center': (x, y)}
    detected_on_this_image = []

    # Iterate Boxes
    for box in det.boxes:
        if int(box.cls[0]) != BIB_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1: continue

        bib_crop = image[y1:y2, x1:x2]
        if bib_crop.size == 0: continue

        rec_texts, rec_scores, rec_polys = run_ocr_on_crop(ocr, bib_crop)

        # Iterate OCR results
        for idx, text in enumerate(rec_texts):
            if idx >= len(rec_scores) or idx >= len(rec_polys): continue
            
            score = rec_scores[idx]
            poly = rec_polys[idx]

            if score < MIN_SCORE: continue
            if not any(c.isdigit() for c in text): continue

            bib_text = "".join(c for c in text if c.isdigit())

            # --- CONSTRAINT: Min 5 Digits ---
            if len(bib_text) < MIN_DIGITS:
                continue

            # --- DUPLICATE CHECK LOGIC ---
            # Calculate global center of this text
            poly_global = [[p[0] + x1, p[1] + y1] for p in poly]
            
            curr_cx = sum(p[0] for p in poly_global) / 4
            curr_cy = sum(p[1] for p in poly_global) / 4
            
            is_duplicate = False
            for existing in detected_on_this_image:
                if existing['text'] == bib_text:
                    # Calculate distance between centers
                    dist = math.sqrt((curr_cx - existing['cx'])**2 + (curr_cy - existing['cy'])**2)
                    # If same number is found within 50 pixels, it's a duplicate YOLO box
                    if dist < 50:
                        is_duplicate = True
                        break
            
            if is_duplicate:
                continue

            # Register this detection
            detected_on_this_image.append({'text': bib_text, 'cx': curr_cx, 'cy': curr_cy})

            # --- DB SAVE ---
            save_to_db(bib_text, str(img_path))

            # --- DRAWING ---
            pts = np.array(poly_global, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            
            x_min = int(min(p[0] for p in poly_global))
            y_min = int(min(p[1] for p in poly_global))

            cv2.putText(image, bib_text, (x_min, max(0, y_min - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 0, 255),
                        FONT_THICKNESS, cv2.LINE_AA)

    out_path = output_dir / img_path.name
    cv2.imwrite(str(out_path), image)
    
    # THE ONLY PRINT STATEMENT (Success)
    print(f"{img_path.name} processed")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Setup DB
    if not init_database():
        print("[CRITICAL] Database setup failed. Exiting.")
        return

    # 2. Get list of already processed files
    processed_files = get_processed_images()
    
    # 3. Init Models
    yolo_model, ocr = init_models()

    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    image_files = [p for p in input_dir.iterdir() if p.is_file() and is_image_file(p)]

    for img_path in image_files:
        # 4. Check Skip Logic
        if str(img_path) in processed_files:
            # Silent skip
            continue

        process_image(yolo_model, ocr, img_path, output_dir)

if __name__ == "__main__":
    main()