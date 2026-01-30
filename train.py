#!/usr/bin/env python3
"""
Vehicle Tracking System - Model Training Script
Trains YOLOv8 model on vehicle dataset
"""

import os
import torch
from ultralytics import YOLO
import shutil

def main():
    # Check GPU
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Paths
    DATA_YAML = "Ragnum.v1i.yolov8/data.yaml"
    
    # Load model
    print("\nLoading YOLOv8n model...")
    model = YOLO("yolov8n.pt")
    
    # Train
    print("\nStarting training...")
    model.train(
        data=DATA_YAML,
        epochs=50,
        imgsz=640,
        batch=16,
        patience=10,
        plots=True,
        device=0 if torch.cuda.is_available() else 'cpu',
        project='runs/detect',
        name='train'
    )
    
    # Validate
    print("\nValidating model...")
    best_model = YOLO('runs/detect/train/weights/best.pt')
    metrics = best_model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    # Save final model
    shutil.copy('runs/detect/train/weights/best.pt', 'final.pt')
    print("\nModel saved as final.pt")

if __name__ == "__main__":
    main()
