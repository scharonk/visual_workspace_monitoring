# Visual Workspace Monitoring

A computer-vision system for real-time monitoring of a laboratory workspace. It uses Intel RealSense depth cameras, ArUco marker-based robot pose estimation, and YOLOv8 object detection to track robots and well-plates on an Opentrons liquid-handling deck.

---

## Features

- **ArUco robot tracking** — detects and estimates the 6-DoF pose of multiple robots (Opentrons, Denso, …) from individual ArUco markers, each with a configurable dictionary type, physical size, and display colour.
- **Opentrons slot overlay** — projects the 12 Opentrons deck slots onto the camera frame in real time using the detected robot pose.
- **YOLOv8 well-plate detection** — runs a custom-trained YOLOv8 model (`best.pt`) to detect and segment well-plates; falls back to GrabCut segmentation when the model produces no masks.
- **Dual-camera support** — manages two RealSense streams simultaneously, aligns depth to colour, and composites the feeds side-by-side.
- **End-to-end model training pipeline** — tools for capturing images, merging datasets, splitting train/val sets, and fine-tuning a YOLOv8 model.

---

## Repository layout

```
monitoring/           # Live monitoring application
  main.py             # Single-camera entry point
  dual_camera.py      # Dual-camera entry point
  aruco_tracking.py   # ArUco pose-estimation helpers
  marker_config.py    # Robot/marker configuration loader
  realsense_stream.py # RealSense pipeline utilities
  test_yolo_live.py   # Quick YOLO live-test script
  aruco_marker_config.json   # Marker definitions (overrides defaults)
  opentrons_slot_map.json    # Opentrons deck slot positions (mm)

yolo_prep/            # Model training pipeline
  main_prep.py        # End-to-end prep + train entry point
  collect_data.py     # Image capture from RealSense
  depth_capture.py    # Depth-frame capture helper
  split_data.py       # Train/val dataset splitter (CLI + library)
  train_yolo.py       # YOLOv8 fine-tuning wrapper (CLI + library)
  data.yaml           # Dataset configuration for Ultralytics
  yolov8n.pt          # Base YOLOv8-nano weights

best.pt               # Latest trained well-plate detection model
camera_config.json    # Per-camera exposure / sensor settings
```

---

## Requirements

- Python 3.10+
- [Intel RealSense SDK (librealsense)](https://github.com/IntelRealSense/librealsense) — must be installed separately before installing `pyrealsense2`.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### Live monitoring (single camera)

```bash
cd monitoring
python main.py
```

### Live monitoring (dual camera)

```bash
cd monitoring
python dual_camera.py
```

### Training pipeline

Merge labelled images, split into train/val, and fine-tune the model in one step:

```bash
cd yolo_prep
python main_prep.py
```

Key CLI flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--skip-train` | off | Merge & split only, skip training |
| `--epochs N` | 20 | Training epochs |
| `--batch N` | 8 | Batch size |
| `--imgsz N` | 640 | Input image size |
| `--device` | auto | `cpu`, `0`, `0,1`, … |

After training the best weights are copied to `best.pt` in the project root.

---

## Configuration

### Marker configuration (`monitoring/aruco_marker_config.json`)

Override robot marker properties without editing source code:

```json
{
  "robots": {
    "4": {
      "name": "Opentrons",
      "dict": "DICT_4X4_250",
      "marker_length": 0.04,
      "color": [0, 255, 0]
    }
  },
  "reference_marker": {
    "id": 2,
    "dict": "DICT_4X4_250",
    "marker_length": 0.05,
    "color": [255, 200, 0]
  }
}
```

`marker_length` is in **metres**. `color` is BGR.

### Camera configuration (`camera_config.json`)

Per-serial-number exposure and sensor settings applied at pipeline startup.
