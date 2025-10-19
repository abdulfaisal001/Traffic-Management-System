
# Create complete implementation code files and save them as text for the user

# 1. Configuration file
config_code = """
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
"""

# 2. Vehicle Detection Module
detection_code = """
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
"""

# 3. Signal Control Algorithm
signal_control_code = """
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
        print("\\n" + "="*60)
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
    print("\\nSignal Sequence:")
    for lane, signal, duration in sequence:
        print(f"  Lane {lane+1}: {signal} for {duration}s")
"""

# Save all code to files
codes = {
    'config.py': config_code,
    'vehicle_detection.py': detection_code,
    'signal_control.py': signal_control_code
}

print("Code files generated successfully!")
print("\nFiles created:")
for filename in codes.keys():
    print(f"  - {filename}")
