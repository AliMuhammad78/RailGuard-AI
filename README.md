<div align="center">

# RailGuard AI

### AI-Powered Railway Crossing Monitoring

A computer vision prototype for detecting, tracking and monitoring railway crossing activity from recorded video.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO26s-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?logo=opencv&logoColor=white)
![Version](https://img.shields.io/badge/Version-1.2.0-blue)

[Demo](#demo-and-results) • [Overview](#overview) • [Features](#key-features) • [Architecture](#system-architecture) • [Installation](#installation)

</div>

## Demo and Results

The v1.2 demonstration analyzes a short railway crossing clip containing a pedestrian, a dog and a passing train.

 

https://github.com/user-attachments/assets/294df6ed-a9fe-4c57-8e22-93599793e42c



| Demo configuration | Value |
| --- | --- |
| Detector | YOLO26s (pretrained) |
| Tracker | BoT-SORT |
| Input resolution | 854 × 480 |
| Input frame rate | 25 FPS |
| Processed frames | 413 |
| Clip duration | 16.52 seconds |
| Annotated output resolution | 1280 × 720 |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU (8 GB) |
| Fine-tuning | None |

The v1.2 output demonstrates zone occupancy, an approach-related warning, an observed pedestrian exit and retained uncertainty for unresolved tracks. The final dashboard displayed approximately 20.7 processing FPS for this run; this is not a standardized speed benchmark.

**Source footage:** [Original railway crossing video on YouTube](https://youtu.be/1KT02mXSmgI), credited to the original footage creator (Anna and Nics Cam, as watermarked in the clip). Source footage is not distributed in this repository.

## Overview

**RailGuard AI** explores how computer vision can transform ordinary railway crossing footage into structured monitoring information.

The system uses a pretrained YOLO26s model to detect pedestrians, animals, trains and other supported objects. It combines object tracking, manually calibrated spatial zones and temporal rules to monitor crossing occupancy, identify potential risks and generate visual alerts.

The project focuses on inference, tracking and intelligent post-processing rather than model training or fine-tuning. It operates as a standalone Python video-processing pipeline, without requiring a web frontend.

## Key Features

| Feature | Description |
| --- | --- |
| Object detection | Detects supported objects such as pedestrians, dogs and trains using pretrained YOLO26s. |
| Multi-object tracking | Associates detections across frames using BoT-SORT and track management logic. |
| Zone-based monitoring | Uses calibrated crossing, rail, approach and exit zones to interpret object locations. |
| Dynamic zone visualization | Highlights occupied zones and displays changing monitoring states. |
| Train monitoring | Tracks observed train activity and supports approach-related warnings. |
| Crossing activity analysis | Monitors visible and unresolved users, occupancy and observed exits. |
| Risk assessment | Applies rule-based logic to classify changing conditions into different risk levels. |
| Event logging | Records monitoring events and generates analysis reports. |
| Video visualization | Produces annotated MP4 output with a monitoring dashboard, alerts and event timeline. |
| GPU support | Supports CUDA-accelerated model inference on compatible NVIDIA GPUs. |

## System Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[Frame Extraction]
    B --> C[YOLO26s Object Detection]
    C --> D[BoT-SORT Tracking]
    D --> E[Zone Manager]
    E --> F[Train and Crossing Monitoring]
    F --> G[Rule-Based Risk Engine]
    G --> H[Visualization]
    G --> I[Event Logger]
    H --> J[Annotated Output Video]
    I --> K[Analysis Reports]
```

### Risk Assessment

| State | Meaning |
| --- | --- |
| NORMAL | No active risk identified by the monitoring rules. |
| OCCUPIED | A tracked crossing user is present in a monitored zone. |
| UNKNOWN | Monitoring evidence is incomplete, such as an unconfirmed exit. |
| WARNING | The rules identify a potentially hazardous condition. |
| CRITICAL | The rules identify a higher-priority potential hazard. |

These states represent prototype software rules, not certified railway safety decisions. An UNKNOWN state intentionally retains uncertainty rather than assuming the crossing is clear.

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python 3.11 | Core application development |
| PyTorch | Deep learning inference |
| Ultralytics YOLO26s | Pretrained object detection |
| BoT-SORT | Multi-object tracking |
| OpenCV | Video processing and visualization |
| Shapely | Spatial geometry and zone intersection |
| NumPy | Numerical operations |
| FFmpeg | Video preparation and encoding |
| CUDA | GPU acceleration |

## Project Structure

```text
RailGuard-AI/
├── app/
│   ├── __init__.py
│   ├── barrier_monitor.py
│   ├── config.py
│   ├── detector.py
│   ├── event_logger.py
│   ├── main.py
│   ├── risk_engine.py
│   ├── tracker.py
│   ├── train_monitor.py
│   ├── video_processor.py
│   ├── visualizer.py
│   └── zone_manager.py
├── configs/
│   ├── tracker.yaml
│   └── zones/
├── data/
│   └── videos/
│       ├── demo/
│       └── testing/
├── models/
├── outputs/
│   ├── cache/
│   ├── reports/
│   ├── screenshots/
│   └── videos/
│       ├── baseline/
│       └── visualized/
├── scripts/
│   ├── baseline_detection.py
│   ├── calibrate_zones.py
│   ├── check_environment.py
│   └── download_video.py
├── tests/
│   ├── test_detector.py
│   ├── test_risk_engine.py
│   └── test_zones.py
├── requirements.txt
└── README.md
```

Local video files, model weights and generated outputs are excluded from Git. Empty directories may not appear in a fresh clone.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AliMuhammad78/RailGuard-AI.git
cd RailGuard-AI
```

### 2. Create a Python environment

```bash
conda create -n visiontrack python=3.11 -y
conda activate visiontrack
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU inference, use a PyTorch build compatible with your NVIDIA GPU and CUDA environment. FFmpeg is also recommended for video preparation.

### 4. Prepare local directories

```bash
mkdir -p data/videos/{demo,testing} models
mkdir -p outputs/{cache,reports,screenshots,videos/{baseline,visualized}}
```

Place a video you have permission to use in `data/videos/testing/`. Zone calibration files must match the specific camera view and video dimensions.

### 5. Verify the environment

```bash
python scripts/check_environment.py
```

## Usage

### List available videos

```bash
python -m app.main --list-videos
```

### Inspect available command-line options

```bash
python -m app.main --help
```

Use the video-selection and processing options shown by the CLI to run analysis on a calibrated video. For the original demonstration, the input was named `railway_01_clip.mp4`.

### Supporting scripts

- `scripts/baseline_detection.py` — evaluate pretrained object detection before adding tracking and monitoring logic.
- `scripts/calibrate_zones.py` — define camera-specific monitoring zones.
- `scripts/check_environment.py` — verify installed dependencies and GPU availability.
- `scripts/download_video.py` — prepare source footage where downloading is authorized.

### Outputs

| Directory | Purpose |
| --- | --- |
| `outputs/videos/baseline/` | Baseline object detection videos |
| `outputs/videos/visualized/` | Annotated monitoring videos |
| `outputs/reports/` | Event and analysis reports |
| `outputs/screenshots/` | Saved visual snapshots |

## Current Limitations

- The pretrained model may miss or incorrectly classify small, partially occluded or distant objects.
- Tracking fragmentation and unconfirmed exits can leave unresolved occupancy even when the crossing appears empty.
- Zones are manually calibrated and tied to the camera view.
- Performance varies by resolution, hardware and detection settings.
- Results are based on a short demonstration clip; broader quantitative evaluation is still needed.

RailGuard AI is an educational research and portfolio prototype. It is not a certified or operational railway safety, signaling or barrier-control system.

## Future Improvements

- Improve track identity consistency and exit confirmation.
- Evaluate performance across more camera angles, lighting and weather conditions.
- Measure detection and tracking accuracy using annotated test data.
- Explore a dedicated railway-barrier state detector.
- Investigate fine-tuning and real-time video stream integration.
- Develop an optional monitoring interface.

## Author

**Muhammad Ali**  
Final Year Computer Science Student | Aspiring AI/ML Engineer

[GitHub](https://github.com/AliMuhammad78) • [LinkedIn](https://linkedin.com/in/muhammad-ali-saagar-91294a290)

---

<div align="center">

**RailGuard AI — Exploring safer railway crossings through computer vision.**

</div>
