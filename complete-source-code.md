# Complete Source Code - Smart Traffic Management System

This document contains all the source code files needed to build the traffic management system.

---

## File 1: config.py

```python
# config.py - Configuration parameters for the traffic management system

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
ANNOTATIONS_DIR = os.path.join(DATA_DIR, 'annotations')
MODELS_DIR = os.path.join(DATA_DIR, 'models')

# YOLO Model Configuration
YOLO_MODEL = 'yolov5s'  # Options: yolov5s, yolov5m, yolov5l, yolov5x
YOLO_WEIGHTS = os.path.join(MODELS_DIR, 'best.pt')
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.45

# Vehicle Classes (COCO format)
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle', 
    5: 'bus',
    7: 'truck',
    1: 'bicycle'
}

# Traffic Signal Configuration
NUM_LANES = 4
MIN_GREEN_TIME = 10  # seconds
MAX_GREEN_TIME = 90  # seconds
YELLOW_TIME = 3     # seconds
ALL_RED_TIME = 2    # seconds

# Vehicle Weights for Signal Timing (based on size/priority)
VEHICLE_WEIGHTS = {
    'car': 1.0,
    'motorcycle': 0.5,
    'bicycle': 0.5,
    'bus': 2.0,
    'truck': 2.0
}

# Emergency vehicle detection (optional)
EMERGENCY_PRIORITY = True
EMERGENCY_CLASSES = ['ambulance', 'fire_truck', 'police_car']

# Tracking Configuration
TRACKER_TYPE = 'deepsort'  # Options: deepsort, sort
MAX_AGE = 30
MIN_HITS = 3
IOU_THRESHOLD = 0.3

# Video Processing
FPS = 30
DISPLAY_OUTPUT = True
SAVE_OUTPUT = True
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

# Create directories if they don't exist
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
```

---

## File 2: vehicle_detection.py

```python
# vehicle_detection.py - YOLOv5 based vehicle detection module

import torch
import cv2
import numpy as np
from pathlib import Path
import config

class VehicleDetector:
    def __init__(self, model_path=None, device='cuda'):
        '''
        Initialize YOLOv5 vehicle detector
        
        Args:
            model_path: Path to custom trained weights (optional)
            device: 'cuda' or 'cpu'
        '''
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load YOLOv5 model
        if model_path and Path(model_path).exists():
            self.model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                       path=model_path, force_reload=False)
        else:
            self.model = torch.hub.load('ultralytics/yolov5', config.YOLO_MODEL, 
                                       pretrained=True)
        
        self.model.to(self.device)
        self.model.conf = config.CONFIDENCE_THRESHOLD
        self.model.iou = config.NMS_THRESHOLD
        self.model.classes = list(config.VEHICLE_CLASSES.keys())
        
        print(f"Model loaded on {self.device}")
    
    def detect(self, frame):
        '''
        Detect vehicles in a frame
        
        Args:
            frame: Input image/frame (BGR format)
            
        Returns:
            detections: List of [x1, y1, x2, y2, confidence, class_id]
        '''
        # Run inference
        results = self.model(frame, size=config.IMAGE_SIZE)
        
        # Extract detections
        detections = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, class]
        
        return detections
    
    def count_vehicles(self, detections):
        '''
        Count vehicles by class
        
        Args:
            detections: Output from detect()
            
        Returns:
            counts: Dictionary with vehicle counts per class
        '''
        counts = {cls: 0 for cls in config.VEHICLE_CLASSES.values()}
        
        for det in detections:
            class_id = int(det[5])
            if class_id in config.VEHICLE_CLASSES:
                class_name = config.VEHICLE_CLASSES[class_id]
                counts[class_name] += 1
        
        return counts
    
    def draw_detections(self, frame, detections):
        '''
        Draw bounding boxes on frame
        
        Args:
            frame: Input frame
            detections: Detection results
            
        Returns:
            annotated_frame: Frame with bounding boxes
        '''
        annotated_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            class_id = int(cls)
            
            if class_id in config.VEHICLE_CLASSES:
                label = f"{config.VEHICLE_CLASSES[class_id]} {conf:.2f}"
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label background
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), (0, 255, 0), -1)
                
                # Draw label text
                cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return annotated_frame


# Example usage
if __name__ == '__main__':
    # Initialize detector
    detector = VehicleDetector()
    
    # Test with image
    image_path = 'test_image.jpg'
    if Path(image_path).exists():
        frame = cv2.imread(image_path)
        
        # Detect vehicles
        detections = detector.detect(frame)
        
        # Count vehicles
        counts = detector.count_vehicles(detections)
        print(f"Vehicle counts: {counts}")
        
        # Draw detections
        result_frame = detector.draw_detections(frame, detections)
        
        # Display
        cv2.imshow('Detection Result', result_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
```

---

## File 3: signal_control.py

```python
# signal_control.py - Dynamic traffic signal timing algorithm

import numpy as np
import time
from collections import deque
import config

class TrafficSignalController:
    def __init__(self, num_lanes=4):
        '''
        Initialize traffic signal controller
        
        Args:
            num_lanes: Number of lanes at intersection
        '''
        self.num_lanes = num_lanes
        self.vehicle_counts = {i: 0 for i in range(num_lanes)}
        self.vehicle_weights = {i: 0.0 for i in range(num_lanes)}
        self.current_green_lane = 0
        self.signal_times = {i: config.MIN_GREEN_TIME for i in range(num_lanes)}
        self.history = {i: deque(maxlen=10) for i in range(num_lanes)}
        
    def update_vehicle_counts(self, lane_id, vehicle_counts_dict):
        '''
        Update vehicle counts for a specific lane
        
        Args:
            lane_id: Lane identifier (0 to num_lanes-1)
            vehicle_counts_dict: Dictionary with counts per vehicle type
        '''
        if lane_id >= self.num_lanes:
            return
        
        # Calculate total count
        total_count = sum(vehicle_counts_dict.values())
        self.vehicle_counts[lane_id] = total_count
        
        # Calculate weighted count based on vehicle types
        weighted_count = 0.0
        for vehicle_type, count in vehicle_counts_dict.items():
            weight = config.VEHICLE_WEIGHTS.get(vehicle_type, 1.0)
            weighted_count += count * weight
        
        self.vehicle_weights[lane_id] = weighted_count
        
        # Store in history
        self.history[lane_id].append(weighted_count)
    
    def calculate_green_time(self, lane_id):
        '''
        Calculate optimal green time for a lane
        
        Args:
            lane_id: Lane identifier
            
        Returns:
            green_time: Calculated green time in seconds
        '''
        # Base calculation on weighted vehicle count
        weighted_count = self.vehicle_weights[lane_id]
        
        # Calculate green time (linear relationship)
        # Formula: green_time = base_time + (vehicles * time_per_vehicle)
        time_per_vehicle = 2.5  # seconds per vehicle
        green_time = config.MIN_GREEN_TIME + (weighted_count * time_per_vehicle)
        
        # Apply bounds
        green_time = max(config.MIN_GREEN_TIME, min(green_time, config.MAX_GREEN_TIME))
        
        # Consider historical average
        if len(self.history[lane_id]) > 0:
            avg_historical = np.mean(list(self.history[lane_id]))
            # Blend current and historical (70% current, 30% historical)
            adjusted_time = config.MIN_GREEN_TIME + ((weighted_count * 0.7 + avg_historical * 0.3) * time_per_vehicle)
            green_time = max(config.MIN_GREEN_TIME, min(adjusted_time, config.MAX_GREEN_TIME))
        
        self.signal_times[lane_id] = int(green_time)
        return int(green_time)
    
    def get_next_green_lane(self):
        '''
        Determine which lane should get green signal next
        
        Returns:
            next_lane: Lane ID that should get green next
            duration: Duration for green signal
        '''
        # Priority-based selection
        # Lane with highest weighted vehicle count gets priority
        
        max_weight = -1
        next_lane = (self.current_green_lane + 1) % self.num_lanes
        
        for lane_id in range(self.num_lanes):
            weight = self.vehicle_weights[lane_id]
            if weight > max_weight:
                max_weight = weight
                next_lane = lane_id
        
        # Calculate green time for selected lane
        duration = self.calculate_green_time(next_lane)
        
        # Update current lane
        self.current_green_lane = next_lane
        
        return next_lane, duration
    
    def get_signal_sequence(self):
        '''
        Get complete signal cycle sequence
        
        Returns:
            sequence: List of (lane_id, signal_type, duration) tuples
        '''
        sequence = []
        lanes_priority = sorted(range(self.num_lanes), 
                              key=lambda x: self.vehicle_weights[x], 
                              reverse=True)
        
        for lane_id in lanes_priority:
            # Green signal
            green_time = self.calculate_green_time(lane_id)
            sequence.append((lane_id, 'GREEN', green_time))
            
            # Yellow signal
            sequence.append((lane_id, 'YELLOW', config.YELLOW_TIME))
            
            # All red (transition)
            sequence.append((lane_id, 'RED', config.ALL_RED_TIME))
        
        return sequence
    
    def print_status(self):
        '''Print current traffic status'''
        print("\n" + "="*60)
        print("TRAFFIC SIGNAL STATUS")
        print("="*60)
        for lane_id in range(self.num_lanes):
            count = self.vehicle_counts[lane_id]
            weight = self.vehicle_weights[lane_id]
            signal_time = self.signal_times[lane_id]
            status = "🟢 GREEN" if lane_id == self.current_green_lane else "🔴 RED"
            print(f"Lane {lane_id+1}: {status} | Vehicles: {count} | "
                  f"Weight: {weight:.2f} | Green Time: {signal_time}s")
        print("="*60)


# Example usage
if __name__ == '__main__':
    controller = TrafficSignalController(num_lanes=4)
    
    # Simulate vehicle counts for different lanes
    controller.update_vehicle_counts(0, {'car': 15, 'bus': 2, 'motorcycle': 5})
    controller.update_vehicle_counts(1, {'car': 8, 'truck': 1})
    controller.update_vehicle_counts(2, {'car': 20, 'bus': 3})
    controller.update_vehicle_counts(3, {'car': 5})
    
    # Get signal sequence
    controller.print_status()
    
    sequence = controller.get_signal_sequence()
    print("\nSignal Sequence:")
    for lane, signal, duration in sequence:
        print(f"  Lane {lane+1}: {signal} for {duration}s")
```

---

## File 4: main.py

```python
# main.py - Main execution script for traffic management system

import cv2
import torch
import numpy as np
from pathlib import Path
import time
import argparse

from vehicle_detection import VehicleDetector
from signal_control import TrafficSignalController
import config

class TrafficManagementSystem:
    def __init__(self, video_sources, model_path=None):
        '''
        Initialize the complete traffic management system
        
        Args:
            video_sources: List of video file paths or camera indices for each lane
            model_path: Path to custom YOLO model (optional)
        '''
        self.video_sources = video_sources
        self.num_lanes = len(video_sources)
        
        # Initialize detector
        self.detector = VehicleDetector(model_path=model_path)
        
        # Initialize signal controller
        self.controller = TrafficSignalController(num_lanes=self.num_lanes)
        
        # Initialize video captures
        self.captures = []
        for source in video_sources:
            if isinstance(source, int):
                cap = cv2.VideoCapture(source)
            else:
                cap = cv2.VideoCapture(str(source))
            self.captures.append(cap)
        
        # Output video writer
        self.writer = None
        if config.SAVE_OUTPUT:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_path = Path(config.OUTPUT_DIR) / 'traffic_output.mp4'
            self.writer = cv2.VideoWriter(str(output_path), fourcc, 
                                         config.FPS, (1920, 1080))
    
    def process_lane(self, lane_id, frame):
        '''
        Process a single lane frame
        
        Args:
            lane_id: Lane identifier
            frame: Video frame
            
        Returns:
            annotated_frame: Frame with detections
            vehicle_counts: Dictionary of vehicle counts
        '''
        # Detect vehicles
        detections = self.detector.detect(frame)
        
        # Count vehicles
        vehicle_counts = self.detector.count_vehicles(detections)
        
        # Draw detections
        annotated_frame = self.detector.draw_detections(frame, detections)
        
        # Add lane info
        lane_text = f"Lane {lane_id + 1} - Total: {sum(vehicle_counts.values())}"
        cv2.putText(annotated_frame, lane_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        return annotated_frame, vehicle_counts
    
    def create_display_grid(self, frames):
        '''
        Create a grid display of all lane feeds
        
        Args:
            frames: List of frames from all lanes
            
        Returns:
            grid: Combined grid image
        '''
        # Resize all frames to same size
        target_size = (960, 540)
        resized = [cv2.resize(f, target_size) for f in frames]
        
        # Create 2x2 grid
        if len(resized) == 4:
            top = np.hstack([resized[0], resized[1]])
            bottom = np.hstack([resized[2], resized[3]])
            grid = np.vstack([top, bottom])
        elif len(resized) == 2:
            grid = np.hstack([resized[0], resized[1]])
        else:
            grid = resized[0]
        
        return grid
    
    def add_signal_info(self, frame):
        '''
        Add traffic signal information overlay
        
        Args:
            frame: Input frame
            
        Returns:
            frame: Frame with signal info overlay
        '''
        # Create info panel
        panel_height = 200
        panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        # Add signal timing info
        y_offset = 30
        cv2.putText(panel, "TRAFFIC SIGNAL STATUS", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 40
        current_lane = self.controller.current_green_lane
        
        for lane_id in range(self.num_lanes):
            count = self.controller.vehicle_counts[lane_id]
            signal_time = self.controller.signal_times[lane_id]
            
            if lane_id == current_lane:
                color = (0, 255, 0)  # Green
                status = "GREEN"
            else:
                color = (0, 0, 255)  # Red
                status = "RED"
            
            text = f"Lane {lane_id+1}: {status} | Vehicles: {count} | Time: {signal_time}s"
            cv2.putText(panel, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_offset += 30
        
        # Combine with main frame
        result = np.vstack([frame, panel])
        return result
    
    def run(self, duration=None):
        '''
        Run the traffic management system
        
        Args:
            duration: Maximum duration in seconds (None for continuous)
        '''
        print("Starting Traffic Management System...")
        print(f"Processing {self.num_lanes} lanes")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    break
                
                frames = []
                all_vehicle_counts = []
                
                # Process each lane
                for lane_id, cap in enumerate(self.captures):
                    ret, frame = cap.read()
                    if not ret:
                        # Loop video or break
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()
                        if not ret:
                            continue
                    
                    # Process frame
                    annotated_frame, vehicle_counts = self.process_lane(lane_id, frame)
                    frames.append(annotated_frame)
                    all_vehicle_counts.append(vehicle_counts)
                    
                    # Update controller every 30 frames (1 second at 30fps)
                    if frame_count % 30 == 0:
                        self.controller.update_vehicle_counts(lane_id, vehicle_counts)
                
                # Update signal timing every 3 seconds
                if frame_count % 90 == 0:
                    next_lane, duration_time = self.controller.get_next_green_lane()
                    self.controller.print_status()
                
                # Create display
                if frames:
                    grid = self.create_display_grid(frames)
                    display = self.add_signal_info(grid)
                    
                    # Show output
                    if config.DISPLAY_OUTPUT:
                        cv2.imshow('Traffic Management System', display)
                    
                    # Save output
                    if self.writer:
                        self.writer.write(display)
                    
                    # Handle key press
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        # Save screenshot
                        screenshot_path = Path(config.OUTPUT_DIR) / f'screenshot_{frame_count}.jpg'
                        cv2.imwrite(str(screenshot_path), display)
                        print(f"Screenshot saved: {screenshot_path}")
                
                frame_count += 1
                
                # Print progress every 100 frames
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"Processed {frame_count} frames | FPS: {fps:.2f}")
        
        except KeyboardInterrupt:
            print("\nStopping system...")
        
        finally:
            # Cleanup
            for cap in self.captures:
                cap.release()
            if self.writer:
                self.writer.release()
            cv2.destroyAllWindows()
            
            print(f"\nTotal frames processed: {frame_count}")
            print(f"Total time: {time.time() - start_time:.2f}s")


def main():
    parser = argparse.ArgumentParser(description='Traffic Management System')
    parser.add_argument('--videos', nargs='+', required=True,
                       help='Video file paths for each lane')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to custom YOLO model')
    parser.add_argument('--duration', type=int, default=None,
                       help='Maximum duration in seconds')
    
    args = parser.parse_args()
    
    # Initialize and run system
    system = TrafficManagementSystem(args.videos, model_path=args.model)
    system.run(duration=args.duration)


if __name__ == '__main__':
    # Example usage
    video_sources = [
        'data/raw/lane1.mp4',
        'data/raw/lane2.mp4',
        'data/raw/lane3.mp4',
        'data/raw/lane4.mp4'
    ]
    
    system = TrafficManagementSystem(video_sources)
    system.run(duration=60)
```

---

## File 5: utils.py

```python
# utils.py - Utility functions

import cv2
import numpy as np
from pathlib import Path
import csv

def convert_to_yolo_format(bbox, image_width, image_height):
    '''Convert bounding box to YOLO format'''
    x1, y1, x2, y2 = bbox
    
    x_center = (x1 + x2) / 2.0 / image_width
    y_center = (y1 + y2) / 2.0 / image_height
    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height
    
    return [x_center, y_center, width, height]


def log_traffic_data(lane_id, vehicle_counts, timestamp, log_file):
    '''Log traffic data to CSV'''
    file_exists = Path(log_file).exists()
    
    with open(log_file, 'a', newline='') as f:
        fieldnames = ['timestamp', 'lane_id', 'total_vehicles'] + list(vehicle_counts.keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        row = {
            'timestamp': timestamp,
            'lane_id': lane_id,
            'total_vehicles': sum(vehicle_counts.values()),
            **vehicle_counts
        }
        writer.writerow(row)


def draw_signal_lights(frame, lane_id, signal_state, position):
    '''Draw traffic signal lights on frame'''
    x, y = position
    radius = 15
    spacing = 40
    
    # Draw signal box
    cv2.rectangle(frame, (x-10, y-10), (x+30, y+spacing*2+20), (0, 0, 0), -1)
    cv2.rectangle(frame, (x-10, y-10), (x+30, y+spacing*2+20), (255, 255, 255), 2)
    
    # Draw lights
    colors = {
        'RED': (0, 0, 255),
        'YELLOW': (0, 255, 255),
        'GREEN': (0, 255, 0)
    }
    
    # Red light
    color = colors['RED'] if signal_state == 'RED' else (50, 50, 50)
    cv2.circle(frame, (x+10, y), radius, color, -1)
    
    # Yellow light
    color = colors['YELLOW'] if signal_state == 'YELLOW' else (50, 50, 50)
    cv2.circle(frame, (x+10, y+spacing), radius, color, -1)
    
    # Green light
    color = colors['GREEN'] if signal_state == 'GREEN' else (50, 50, 50)
    cv2.circle(frame, (x+10, y+spacing*2), radius, color, -1)
    
    # Add lane label
    cv2.putText(frame, f"Lane {lane_id+1}", (x-5, y+spacing*2+40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
```

---

## File 6: requirements.txt

```
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.5.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
Pillow>=8.3.0
PyYAML>=5.4.0
tqdm>=4.62.0
scipy>=1.7.0
scikit-learn>=0.24.0
```

---

## Installation Instructions

1. Create project directory:
```bash
mkdir traffic_management_system
cd traffic_management_system
```

2. Create all Python files above with their respective content

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the system:
```bash
python main.py --videos lane1.mp4 lane2.mp4 lane3.mp4 lane4.mp4
```

---

## Quick Start Example

```python
# Quick test script
from vehicle_detection import VehicleDetector
from signal_control import TrafficSignalController

# Initialize components
detector = VehicleDetector()
controller = TrafficSignalController(num_lanes=4)

# Test detection
import cv2
frame = cv2.imread('test_image.jpg')
detections = detector.detect(frame)
counts = detector.count_vehicles(detections)

# Update traffic control
controller.update_vehicle_counts(0, counts)
controller.print_status()
```

This completes all source code files needed for the project!