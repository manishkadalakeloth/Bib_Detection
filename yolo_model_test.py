import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO

# ==================================================================================
# 🟢 USER CONFIGURATION
# ==================================================================================
# Path to the folder containing your bulk images
INPUT_FOLDER = r"C:\Users\kadal\Downloads\daat"

# Path to the folder where annotated images will be saved
OUTPUT_FOLDER = r"C:\Users\kadal\Downloads\New folder"

# Path to your trained YOLO model (best.pt)
MODEL_PATH = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\models\person_and_bib.pt"
YOLO_CONF_THRESHOLD = 0.20

# Class IDs (Based on your training: 0=Bib, 1=Person)
CLASS_ID_BIB = 0
CLASS_ID_PERSON = 1

# ==================================================================================

def main():
    # 1. Setup
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Starting Processing on device: {device}")

    # 2. Initialize Model
    print("⏳ Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 3. Process Images
    image_files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    total_files = len(image_files)
    
    print(f"📂 Found {total_files} images. Starting detection & cropping...\n")

    count_crops = 0

    for idx, img_file in enumerate(image_files):
        img_path = os.path.join(INPUT_FOLDER, img_file)
        
        original_img = cv2.imread(img_path)
        if original_img is None:
            continue

        # A. Grayscale Conversion (Matching Training Logic)
        gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        input_img = cv2.merge([gray, gray, gray])

        # B. YOLO Inference
        results = model.predict(input_img, conf=YOLO_CONF_THRESHOLD, verbose=False)
        result = results[0]
        
        # C. Separate Detections by Class
        boxes = result.boxes.cpu().numpy()
        persons = []
        bibs = []

        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id == CLASS_ID_PERSON:
                persons.append(box)
            elif cls_id == CLASS_ID_BIB:
                bibs.append(box)

        # D. Hierarchical Processing: Person -> Bib
        # We iterate through persons first, then look for bibs belonging to them.
        
        for p_idx, person in enumerate(persons):
            px1, py1, px2, py2 = person.xyxy[0].astype(int)
            
            # Check for corresponding bibs inside this person
            for b_idx, bib in enumerate(bibs):
                bx1, by1, bx2, by2 = bib.xyxy[0].astype(int)
                
                # Calculate Bib Center
                b_center_x = (bx1 + bx2) / 2
                b_center_y = (by1 + by2) / 2
                
                # LOGIC: Is the bib center inside the person box?
                if (px1 < b_center_x < px2) and (py1 < b_center_y < py2):
                    
                    # Found a bib for this person! Crop it.
                    h, w, _ = original_img.shape
                    
                    # Ensure crop is within image bounds
                    bx1_c = max(0, bx1)
                    by1_c = max(0, by1)
                    bx2_c = min(w, bx2)
                    by2_c = min(h, by2)
                    
                    bib_crop = original_img[by1_c:by2_c, bx1_c:bx2_c]
                    
                    if bib_crop.size > 0:
                        # Construct Filename: OriginalName_PersonID_BibID.jpg
                        base_name = os.path.splitext(img_file)[0]
                        crop_filename = f"{base_name}_p{p_idx}_bib.jpg"
                        save_path = os.path.join(OUTPUT_FOLDER, crop_filename)
                        
                        cv2.imwrite(save_path, bib_crop)
                        count_crops += 1

        print(f"[{idx+1}/{total_files}] Processed: {img_file}")

    print(f"\n✅ All Done! Generated {count_crops} crops in: {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()