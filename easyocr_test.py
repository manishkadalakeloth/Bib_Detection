import os
import cv2
import easyocr
import numpy as np
import re

# ==================================================================================
# 🟢 USER CONFIGURATION
# ==================================================================================
INPUT_FOLDER = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\TEST_DATA\output"      # Folder containing your images
OUTPUT_FOLDER = r"C:\Users\kadal\Documents\Timing\Bib_Detection\Bib_detection\TEST_DATA\ocr_test" # Folder to save results

# Confidence Threshold: Ignore text with low confidence (0.0 to 1.0)
CONF_THRESHOLD = 0.4 
# ==================================================================================

def draw_label(img, text, top_left, bottom_right, bg_color=(0, 255, 0), text_color=(0, 0, 0)):
    """
    Draws a box and text label on the image.
    """
    # Draw the bounding box
    cv2.rectangle(img, top_left, bottom_right, bg_color, 2)

    # Draw the label background and text
    font_scale = 0.7
    font_thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    
    # Place text label just above the box
    label_x = top_left[0]
    label_y = top_left[1] - 5
    
    # Background for text
    cv2.rectangle(img, (label_x, label_y - text_height - 5), (label_x + text_width + 5, label_y + 5), bg_color, cv2.FILLED)
    
    # Text
    cv2.putText(img, text, (label_x, label_y), font, font_scale, text_color, font_thickness)

def main():
    # 1. Setup
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    print("⏳ Initializing EasyOCR (This might take a moment to load model into GPU)...")
    # 'en' for English. gpu=True uses your CUDA setup.
    reader = easyocr.Reader(['en'], gpu=True) 

    # 2. Get Images
    image_files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    total_files = len(image_files)
    
    print(f"🚀 Processing {total_files} images with EasyOCR...\n")

    for idx, img_file in enumerate(image_files):
        img_path = os.path.join(INPUT_FOLDER, img_file)
        
        # Load Image
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        annotated_img = img.copy()
        
        # 3. Run Inference
        # allowlist='0123456789' forces it to only look for numbers (helps accuracy for bibs)
        results = reader.readtext(img, allowlist='0123456789')

        detected_count = 0

        # 4. Process Results
        for (bbox, text, conf) in results:
            if conf > CONF_THRESHOLD:
                # Clean text (redundant with allowlist, but good safety)
                text_clean = re.sub(r'[^0-9]', '', text)
                
                if len(text_clean) > 0:
                    # EasyOCR returns bbox as [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
                    # We convert to top-left and bottom-right for OpenCV
                    tl = (int(bbox[0][0]), int(bbox[0][1]))
                    br = (int(bbox[2][0]), int(bbox[2][1]))

                    draw_label(annotated_img, f"#{text_clean}", tl, br)
                    detected_count += 1

        # 5. Save Result
        save_path = os.path.join(OUTPUT_FOLDER, img_file)
        cv2.imwrite(save_path, annotated_img)
        
        print(f"[{idx+1}/{total_files}] {img_file} : Detected {detected_count} numbers")

    print(f"\n✅ All Done! Check folder: {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()