#!/usr/bin/env python3
"""
Real-time object detection using webcam and YOLOv8
Usage: python detect_webcam.py
Press 'q' to quit
"""

import cv2
from ultralytics import YOLO
import time

def detect_webcam(model_size='n', confidence=0.25, camera_id=0):
    """
    Real-time object detection from webcam

    Args:
        model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
        confidence: Confidence threshold (0-1)
        camera_id: Camera device ID (usually 0 for default webcam)
    """
    # Load model
    print(f"Loading YOLOv8{model_size} model...")
    model = YOLO(f'yolov8{model_size}.pt')

    # Open webcam
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Webcam resolution: {width}x{height}")
    print("\nPress 'q' to quit")

    # FPS calculation
    fps_counter = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break

        # Run inference
        results = model(frame, conf=confidence, verbose=False)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Calculate FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
        else:
            fps = fps_counter / max(elapsed_time, 0.001)

        # Display FPS on frame
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display detected objects count
        num_objects = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Objects: {num_objects}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('YOLOv8 Real-time Detection', annotated_frame)

        # Print detected objects to console
        if num_objects > 0:
            objects = [model.names[int(box.cls[0])] for box in results[0].boxes]
            print(f"\rDetected: {', '.join(set(objects))}", end='', flush=True)

        # Break on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nWebcam closed")

if __name__ == "__main__":
    # Use 'n' (nano) model for best real-time performance
    # Change to 's', 'm', 'l', or 'x' for better accuracy (slower)
    detect_webcam(model_size='n', confidence=0.25)
