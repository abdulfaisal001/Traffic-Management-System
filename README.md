# Smart Traffic Management System

## 🚦 Overview

A fully functional and production-ready system for real-time traffic signal control using **YOLOv5-based vehicle detection**. Detects, counts, and classifies vehicles in camera feeds and dynamically adapts signal timings to optimize intersection flow. Built for scalable deployment, reproducible results, and extensibility.

---

## ✨ Key Features

- **Real-Time Vehicle Detection:** Car, bus, truck, motorcycle, bicycle detection using YOLOv5
- **Dynamic Signal Control:** Traffic lights adapt based on live vehicle counts and density
- **Weighted Priority Algorithm:** Buses/trucks get greater green time than motorcycles/bicycles
- **Multi-Camera/Lane Support:** Runs for 2, 3, or 4-lane junctions
- **Data Logging & Analysis:** Periodic CSV logging for visualization & reporting
- **Easy Configuration:** All parameters in `config.py`
- **Scalable & Modular:** Plug-in new detectors, add features, or scale up
- **Dashboard Ready:** Designed for easy web dashboard/data export integration

---

## 🏗️ Project Structure

```
traffic_management_system/
├── config.py               # System settings
├── vehicle_detection.py    # YOLOv5 detection logic
├── signal_control.py       # Traffic light timing engine
├── main.py                 # Main execution loop
├── utils.py                # Helper functions
├── requirements.txt        # Python dependencies
├── data/                   # Store videos and trained models here
│   ├── raw/                # Raw video feeds or images
│   └── models/             # Custom-trained YOLO weights
├── output/                 # Log files and result videos
└── README.md
```

---

## 💾 Installation

**Step 1:** Clone this repository

```bash
git clone https://github.com/your-username/traffic_management_system.git
cd traffic_management_system
```

**Step 2:** Install all dependencies (Python 3.8+)

```bash
pip install -r requirements.txt
```

**Step 3:** Download YOLOv5 module (auto on first run) or add custom weights in `data/models/`

---

## ⚙️ Configuration

Edit `config.py` to customize:

- Model selection & location (pre-trained or custom YOLOv5)
- Minimum/maximum green light time
- Number of lanes
- Vehicle class weights/priorities
- Detection and NMS thresholds

---

## 🚀 Usage Examples

### Run with 4 video files (4-lane junction):
```bash
python main.py --videos data/raw/lane1.mp4 data/raw/lane2.mp4 data/raw/lane3.mp4 data/raw/lane4.mp4
```

### Run for live webcams (IDs 0-3):
```bash
python main.py --videos 0 1 2 3
```

### With custom model weights & limited duration:
```bash
python main.py --videos lane1.mp4 lane2.mp4 --model data/models/best.pt --duration 120
```

### Key Controls During Runtime
- `q`: Quit system
- `s`: Save screenshot

---

## 🧠 Algorithm Details

- **Detection**: YOLOv5 model (PyTorch) infers on each frame
- **Counting**: Aggregates detected vehicles by class, in each lane
- **Signal Timing**: Calculates green time using:
  ```
  green_time = MIN_GREEN + (weighted_vehicle_count × 2.5 seconds)
  ```
  (Buses/trucks count as 2, motorcycles/bikes as 0.5, etc., set in config.py)
- **Priority**: Highest weighted lane = next green
- **Visualization**: Displays real-time grid with bounding boxes, count overlays, signal states, and logs data

---

## 📊 Outputs & Logging

- **Live video display**: Annotated detections and signals
- **CSV logs**: All vehicle counts by lane and timestamp
- **Screenshot & video output**: Saved on demand or run completion

---

## 🏋️‍♂️ Training a Custom Model (Optional)

1. **Collect traffic images or frames** and annotate using LabelImg or Roboflow
2. **Format in YOLO format:**
   - labels/ and images/ directories (
   - One .txt per image with: `class x_center y_center width height` (normalized)
3. **Create a dataset YAML:**
   - `path: ./dataset`
   - `train:` and `val:` folder structure
   - `names:` list of classes
4. **Train model:**
   ```bash
   python train.py --img 640 --batch 16 --epochs 50 --data dataset.yaml --weights yolov5s.pt
   ```
5. **Copy best model:** Move `best.pt` to `data/models/`

---

## 🖥️ System Requirements

- Python 3.8-3.11
- Windows/Linux/Mac
- 8GB RAM minimum (16GB+ recommended)
- GTX 1650 or better GPU (for real-time detection)

---

## 💡 Troubleshooting
- **Black window?** Check OpenCV install and input video validity
- **YOLO errors?** Update torch, torchvision, and re-install YOLOv5 repo/module
- **Slow detection?** Use yolov5n or yolov5s models, reduce frame/image size in config

---

## 🤝 Contributing

Feel free to fork, create PRs, and improve this project! For new features, create an issue or discussion thread first.

---

## 📜 License

This project is licensed under the MIT License. Free for academic, hobby, and commercial use. Consider acknowledging this repo in your projects.
