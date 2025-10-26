#!/usr/bin/env python3
"""
Object detection on video file using YOLOv8
Usage: python detect_video.py <video_path>
Press 'q' to quit
"""

import sys
import cv2
from ultralytics import YOLO
import time

def detect_video(video_path, model_size='n', confidence=0.25, save_output=True):
    """
    Detect objects in a video file

    Args:
        video_path: Path to the video file
        model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
        confidence: Confidence threshold (0-1)
        save_output: Whether to save annotated video
    """
    # Load model
    print(f"Loading YOLOv8{model_size} model...")
    model = YOLO(f'yolov8{model_size}.pt')

    # Open video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_orig = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps_orig} FPS, {total_frames} frames")

    # Setup video writer if saving output
    if save_output:
        output_path = f"detected_{video_path.split('/')[-1]}"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps_orig, (width, height))
        print(f"Output will be saved to: {output_path}")

    print("\nProcessing video... Press 'q' to quit")

    # FPS calculation
    fps_counter = 0
    start_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run inference
        results = model(frame, conf=confidence, verbose=False)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Calculate processing FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
        else:
            fps = fps_counter / max(elapsed_time, 0.001)

        # Display info on frame
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        num_objects = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Objects: {num_objects}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Progress
        progress = (frame_count / total_frames) * 100
        cv2.putText(annotated_frame, f"Progress: {progress:.1f}%", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Save frame if output enabled
        if save_output:
            out.write(annotated_frame)

        # Display frame
        cv2.imshow('YOLOv8 Video Detection', annotated_frame)

        # Print progress
        print(f"\rFrame {frame_count}/{total_frames} ({progress:.1f}%) - Objects: {num_objects}",
              end='', flush=True)

        # Break on 'q' press or space to pause
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n\nStopping...")
            break
        elif key == ord(' '):
            print("\n\nPaused. Press space to continue, 'q' to quit")
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord(' '):
                    break
                elif key == ord('q'):
                    cap.release()
                    if save_output:
                        out.release()
                    cv2.destroyAllWindows()
                    return

    # Cleanup
    cap.release()
    if save_output:
        out.release()
        print(f"\n\nAnnotated video saved to: {output_path}")

    cv2.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_video.py <video_path>")
        print("Example: python detect_video.py video.mp4")
        sys.exit(1)

    video_path = sys.argv[1]
    detect_video(video_path)
