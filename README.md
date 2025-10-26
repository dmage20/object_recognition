# YOLOv8 Real-time Object Detection

A complete setup for real-time object detection using YOLOv8. Budget-friendly and fast - runs locally with no API costs.

## Features

- Real-time webcam detection
- Image file detection
- Video file processing
- 80+ object classes (COCO dataset)
- Fast performance (30-100+ FPS depending on hardware)
- Bounding boxes and confidence scores
- Completely free and runs locally

## Installation

1. Install Python dependencies:

```bash
pip install -r requirements.txt
```

On first run, the YOLOv8 model will be automatically downloaded.

## Usage

### 1. Detect Objects in Images

```bash
python detect_image.py path/to/image.jpg
```

This will:
- Detect all objects in the image
- Print detected objects with confidence scores and coordinates
- Save an annotated image with bounding boxes

### 2. Real-time Webcam Detection

```bash
python detect_webcam.py
```

This will:
- Open your webcam
- Show real-time object detection
- Display FPS and object count
- Press 'q' to quit

### 3. Process Video Files

```bash
python detect_video.py path/to/video.mp4
```

This will:
- Process video frame by frame
- Show detection results in real-time
- Save annotated video
- Press 'q' to quit, 'space' to pause

## Model Options

YOLOv8 comes in 5 sizes. Edit the scripts to change `model_size`:

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| `n` (nano) | Fastest | Good | Real-time webcam, mobile |
| `s` (small) | Fast | Better | Balanced performance |
| `m` (medium) | Medium | Better | Higher accuracy needed |
| `l` (large) | Slower | Best | Accuracy priority |
| `x` (extra large) | Slowest | Best | Maximum accuracy |

**For real-time use, stick with 'n' or 's'.**

## Detected Objects

YOLOv8 can detect 80 object classes including:

- People, animals (cat, dog, bird, etc.)
- Vehicles (car, truck, bus, bicycle, motorcycle, etc.)
- Electronics (phone, laptop, TV, keyboard, mouse, etc.)
- Furniture (chair, table, bed, couch, etc.)
- Food items (apple, banana, sandwich, pizza, etc.)
- Sports equipment (ball, racket, skateboard, etc.)
- And more...

## Performance Tips

1. **Use smaller models for real-time**: YOLOv8n is optimized for speed
2. **Adjust confidence threshold**: Lower values detect more objects but may have false positives
3. **Use GPU if available**: YOLOv8 automatically uses CUDA if installed
4. **Reduce resolution**: Lower resolution = faster processing

## Customization

Edit these parameters in the scripts:

```python
model_size='n'      # Model size: 'n', 's', 'm', 'l', 'x'
confidence=0.25     # Confidence threshold (0-1)
camera_id=0         # Webcam ID (usually 0)
```

## GPU Acceleration (Optional)

For even faster performance, install CUDA-enabled PyTorch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

YOLOv8 will automatically use your GPU if available.

## Troubleshooting

**Webcam not working?**
- Check camera permissions
- Try different `camera_id` values (0, 1, 2, etc.)

**Slow performance?**
- Use smaller model (`model_size='n'`)
- Reduce input resolution
- Close other applications

**Model not downloading?**
- Check internet connection
- Models are cached in `~/.cache/ultralytics/`

## Output Files

- Annotated images: `detected_<original_name>.jpg`
- Annotated videos: `detected_<original_name>.mp4`

## Cost

Completely free! Everything runs locally with no API costs.

## Next Steps

- Fine-tune YOLOv8 on custom datasets
- Export models for mobile deployment (TensorFlow Lite, ONNX)
- Integrate with other applications via Python API
- Add tracking for following objects across frames
