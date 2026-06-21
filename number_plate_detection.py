"""
Number Plate Detection and OCR using YOLO, OpenCV, and EasyOCR
This file is for demonstration purpose in project review.
"""

import cv2
from ultralytics import YOLO
import easyocr

# Load YOLO model (pretrained or fine-tuned)
model = YOLO("yolov8n.pt")

# Load OCR reader
reader = easyocr.Reader(['en'])

def detect_number_plate(image_path):
    # Read image
    img = cv2.imread(image_path)

    # Run YOLO detection
    results = model(img)

    # Loop through detected objects
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])

            # Crop the detected number plate
            plate_img = img[y1:y2, x1:x2]

            # Apply OCR on cropped plate
            ocr_results = reader.readtext(plate_img)

            plate_text = "Not Read"
            if len(ocr_results) > 0:
                plate_text = ocr_results[0][1]  # detected text

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{plate_text} ({confidence:.2f})"
            cv2.putText(img, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            print("Detected Plate:", plate_text)

    # Show result
    cv2.imshow("Number Plate Detection + OCR", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Example usage
if __name__ == "__main__":
    detect_number_plate("test_image.jpg")
