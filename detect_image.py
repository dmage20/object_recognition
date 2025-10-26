#!/usr/bin/env python3
"""
Basic image object detection using YOLOv8
Usage: python detect_image.py <image_path>
"""

import sys
from ultralytics import YOLO
import cv2

def detect_objects(image_path, model_size='n', confidence=0.25):
    """
    Detect objects in a single image

    Args:
        image_path: Path to the image file
        model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
                   n=nano (fastest), x=extra large (most accurate)
        confidence: Confidence threshold (0-1)
    """
    # Load model (downloads automatically on first run)
    print(f"Loading YOLOv8{model_size} model...")
    model = YOLO(f'yolov8{model_size}.pt')

    # Run inference
    print(f"Processing image: {image_path}")
    results = model(image_path, conf=confidence)

    # Process results
    for result in results:
        # Print detected objects
        boxes = result.boxes
        print(f"\nDetected {len(boxes)} objects:")

        for box in boxes:
            # Get class name and confidence
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            conf = float(box.conf[0])

            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            print(f"  - {class_name}: {conf:.2f} confidence at [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")

        # Save annotated image
        annotated = result.plot()
        output_path = f"detected_{image_path.split('/')[-1]}"
        cv2.imwrite(output_path, annotated)
        print(f"\nAnnotated image saved to: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_image.py <image_path>")
        print("Example: python detect_image.py photo.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    detect_objects(image_path)
