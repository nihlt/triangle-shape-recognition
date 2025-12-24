import cv2
import numpy as np
import os
import csv
import re


SCALE_PERCENT = 50
CONTRAST_VAL = 1.50
BRIGHTNESS_VAL = 15
ADAPT_BLOCK_SIZE = 35
ADAPT_C_CONST = 22
MIN_AREA_FILTER = 500
DILATION_ITERATIONS = 3
DUPLICATE_AREA_THRESHOLD = 0.25

###

def get_angle(a, b, c):
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    dot_product = np.dot(ba, bc)
    cosine_angle = np.clip(dot_product / (norm_ba * norm_bc + 1e-9), -1.0, 1.0)
    
    return np.degrees(np.arccos(cosine_angle))


def identify_triangle_type(angles):
    max_angle = max(angles)

    if 82 <= max_angle <= 98:
        return "=90"
    elif max_angle > 98:
        return ">90"
    else:
        return "<90"


def load_answers(csv_path):
    answers = {}

    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return {}
    
    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            next(reader)
        except StopIteration:
            return {}

        for row in reader:
            if not row:
                continue
            try:
                test_id = int(row[0])
                answers[test_id] = {
                    '=90': int(row[1]), 
                    '<90': int(row[2]), 
                    '>90': int(row[3])
                }
            except ValueError:
                continue

    return answers


def preprocess_image(img):
    width = int(img.shape[1] * SCALE_PERCENT / 100)
    height = int(img.shape[0] * SCALE_PERCENT / 100)
    resized_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    img_preprocessed = cv2.convertScaleAbs(resized_img, alpha=CONTRAST_VAL, beta=BRIGHTNESS_VAL)
    
    gray = cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2GRAY)
    gray_blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    block_size = ADAPT_BLOCK_SIZE
    if block_size % 2 == 0:
        block_size += 1
    if block_size < 3:
        block_size = 3
    

    binary = cv2.adaptiveThreshold(
        gray_blurred, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        block_size, 
        ADAPT_C_CONST
    )

    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.dilate(binary, kernel, iterations=DILATION_ITERATIONS)
        
    return resized_img, morph, img_preprocessed


def process_file(filepath, filename_display, expected_counts):
    original_full = cv2.imread(filepath)
    if original_full is None:
        return None

    resized_source, binary_mask, preproc_debug = preprocess_image(original_full)
    output = resized_source.copy()
    
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    valid_triangles = []
    current_counts = {'=90': 0, '<90': 0, '>90': 0}



    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA_FILTER:
            continue

        epsilon = 0.04 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        if len(approx) == 3 and cv2.isContourConvex(approx):
            is_duplicate_line = False

            for existing_cnt in valid_triangles:
                x, y, w, h = cv2.boundingRect(cnt)
                ex, ey, ew, eh = cv2.boundingRect(existing_cnt)
                
                if (x >= ex and y >= ey and (x+w) <= (ex+ew) and (y+h) <= (ey+eh)):
                    existing_area = cv2.contourArea(existing_cnt)
                    if existing_area == 0:
                        continue
                    
                    ratio = area / existing_area
                    if ratio > DUPLICATE_AREA_THRESHOLD:
                        is_duplicate_line = True
                        break
            
            if is_duplicate_line:
                continue
            
            valid_triangles.append(approx)
            
            pts = approx.reshape(3, 2)
            angles = [
                get_angle(pts[1], pts[0], pts[2]),
                get_angle(pts[0], pts[1], pts[2]),
                get_angle(pts[0], pts[2], pts[1])
            ]
            
            tri_type = identify_triangle_type(angles)
            current_counts[tri_type] += 1

            cv2.drawContours(output, [approx], -1, (0, 255, 0), 2)
            
            M = cv2.moments(approx)
            if M['m00'] != 0:
                cx = int(M['m10']/M['m00'])
                cy = int(M['m01']/M['m00'])
                cv2.putText(output, tri_type, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    status_text = "UNKNOWN"
    color = (0, 255, 255)
    is_passed = False
    
    if expected_counts:
        if current_counts == expected_counts:
            status_text = "PASSED"
            color = (0, 255, 0)
            is_passed = True
        else:
            status_text = "FAILED"
            color = (0, 0, 255)
            is_passed = False
            
    print(f"File: {filename_display} | Status: {status_text} | Found: {current_counts} | Expected: {expected_counts}")
    
    cv2.putText(output, f"{status_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    binary_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    cv2.putText(preproc_debug, "Preproc", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.putText(binary_bgr, "Mask", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.putText(output, "Final", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    combined = np.hstack([preproc_debug, binary_bgr, output])
    cv2.imshow(f"Processing: {filename_display}", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return is_passed


def main():
    data_config = [
        {"folder": "data_3", "csv": "answers_3.csv"},
        {"folder": "data_1", "csv": "answers_1.csv"}
    ]

    total_passed = 0
    total_failed = 0

    for config in data_config:
        folder_path = config["folder"]
        csv_path = config["csv"]

        print(f"\nProcessing folder: {folder_path}")
        print(f"Using answers: {csv_path}")

        if not os.path.exists(folder_path):
            print(f"folder not found: {folder_path}")
            continue

        answers_db = load_answers(csv_path)
        files = os.listdir(folder_path)
        files.sort()

        for filename in files:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                filepath = os.path.join(folder_path, filename)
                
                match = re.search(r'(\d+)', filename)
                expected = None
                
                if match:
                    test_id = int(match.group(1))
                    expected = answers_db.get(test_id, None)
                    
                    if expected is None:
                        print(f"No answer for id: {test_id} in {filename}")
                
                result = process_file(filepath, f"{folder_path}/{filename}", expected)

                if expected is not None and result is not None:
                    if result:
                        total_passed += 1
                    else:
                        total_failed += 1

    print("\n\n")
    print("FINAL SUMMARY")
    print(f">passed:   {total_passed}")
    print(f">failed: {total_failed}")

if __name__ == "__main__":
    main()