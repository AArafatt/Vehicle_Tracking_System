# Vehicle Tracking System

Real-time vehicle detection and tracking system using YOLOv8 with GUI interface.

## Features

- Real-time vehicle detection (7 classes)
- Multi-object tracking with unique IDs
- Interactive GUI with performance metrics
- Video processing with annotations
- Model optimization (ONNX export)

## Vehicle Classes

1. Auto Rickshaw
2. Bus
3. Jeep - SUV
4. Motorcycle
5. Private Sedan Car
6. Trailer
7. Truck

## Requirements

- Python 3.8+
- CUDA-capable GPU (optional, for faster inference)

## Installation

```bash
# Clone repository
cd Vehicle-Tracking-System

# Create virtual environment
python -m venv env
source env/bin/activate  # Linux/Mac
# or
env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. GUI Application

```bash
python Gui.py
```

**Features:**
- Select video file, webcam, or IP camera
- Real-time detection with bounding boxes and tracking IDs
- Live FPS, CPU, GPU, Memory metrics
- Adjustable confidence and IOU thresholds
- Export performance reports

### 2. Process Video

```bash
python process_video.py input_video.mp4 -o output_annotated.mp4
```

### 3. Train Model (Optional)

```bash
python train.py
```

Or use Jupyter notebook:
```bash
jupyter notebook train_model.ipynb
```

### 4. Export to ONNX (Optional)

```bash
python Convert_to_Onnx.py
```

## Project Structure

```
Vehicle-Tracking-System/
├── Gui.py                      # Main GUI application
├── process_video.py            # Video processing script
├── train.py                    # Training script
├── Convert_to_Onnx.py          # Model optimization
├── final.pt                    # Trained model weights
├── requirements.txt            # Dependencies
├── Ragnum.v1i.yolov8/         # Dataset
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
└── runs/                       # Training outputs
```

## Performance

- **Model**: YOLOv8n (nano)
- **Average FPS**: 3-5 (CPU), 30-60 (GPU)
- **mAP50**: ~0.85
- **Inference Time**: ~200ms (CPU), ~15ms (GPU)

## Controls

**GUI Buttons:**
- Select Video File / Webcam / IP Camera
- Start Detection / Stop Detection
- Settings (adjust thresholds)
- Export Performance Report

## Troubleshooting

**Low FPS**: Use GPU or reduce video resolution
**Out of Memory**: Reduce batch size or use smaller model
**Model not found**: Ensure `final.pt` exists in project root

## License

CC BY 4.0

## Author

Developed for Regnum Resource Ltd. Vehicle Tracking Challenge
