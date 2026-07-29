# AI-Based Restricted Zone Intrusion Detector

A real-time computer vision surveillance system that detects people using **YOLOv8 Pose**, estimates their **ground-contact position from ankle keypoints**, tracks individuals with **ByteTrack**, and generates reliable **ENTER**, **EXIT**, and **TRACK_LOST** events for user-defined polygonal zones.

Unlike many intrusion-detection demos that rely on the bottom-center of a bounding box, this project estimates a person's position from **pose keypoints**, resulting in more accurate zone-entry decisions.

---

## Features

- Real-time webcam surveillance
- Automatic webcam discovery
- YOLOv8 Pose human detection
- Pose-based ground-contact estimation using ankle keypoints
- Confidence-based keypoint filtering
- ByteTrack multi-object tracking with persistent IDs
- User-defined polygonal surveillance zones
- Multiple overlapping zones
- Three zone categories:
  - Restricted
  - Warning
  - Safe
- Independent state tracking for every `(Track ID, Zone ID)` pair
- ENTER, EXIT and TRACK_LOST event generation
- Zone duration calculation
- Evidence screenshot capture for restricted-zone entry
- Append-only JSONL event logging
- Zone save/load functionality
- Camera resolution validation
- Interactive OpenCV dashboard
- Unit tests for core components

---

# Demo

## Live Monitoring

> Add screenshot here

```
assets/live_monitoring.png
```

---

## Zone Setup

> Add screenshot here

```
assets/zone_setup.png
```

---

## Intrusion Detection

> Add screenshot here

```
assets/intrusion_detection.png
```

---

# System Architecture

```
                Webcam
                   │
                   ▼
        OpenCV Video Capture
                   │
                   ▼
         YOLOv8 Pose Detection
                   │
      ┌────────────┴────────────┐
      ▼                         ▼
 Bounding Boxes          Pose Keypoints
      │                         │
      └────────────┬────────────┘
                   ▼
     Pose-Based Ground Contact Point
                   ▼
     ByteTrack Multi-Object Tracking
                   ▼
     Polygon Zone Membership Test
                   ▼
         ENTER / EXIT Engine
                   ▼
      JSON Logs + Screenshots
                   ▼
          OpenCV Dashboard
```

---

# Why This Is an Engineering Project

This project is more than running a pretrained object detector.

The application separates **computer vision inference** from **surveillance state management**, allowing it to behave like a practical monitoring system rather than producing repeated frame-by-frame detections.

Pipeline:

```
Webcam Frame
        │
        ▼
YOLOv8 Pose
(Person Detection + Pose Keypoints)
        │
        ▼
ByteTrack
(Persistent Person IDs)
        │
        ▼
Ground Contact Estimation
(Ankle Keypoints)
        │
        ▼
Polygon Zone Evaluation
        │
        ▼
ENTER / EXIT Event Engine
        │
        ▼
JSON Audit Log
+
Evidence Screenshots
```

---

# Why Pose Instead of Bounding Boxes?

Many surveillance demos determine whether someone entered a restricted area by using the **bottom-center of the person's bounding box**.

Although simple, this is only an approximation and becomes unreliable when:

- the person is leaning
- the bounding box changes shape
- the camera angle changes
- one leg is extended

Instead, this project estimates the person's **ground-contact position** using YOLO Pose ankle keypoints.

Ground-contact point:

- midpoint of both ankles when both are reliable
- single ankle if only one passes the confidence threshold
- no bounding-box approximation

Advantages:

- More accurate intrusion detection
- Better robustness to perspective
- More realistic representation of where a person is actually standing

---

# Why ByteTrack?

YOLO performs object detection independently on every frame.

Without tracking:

```
Frame 1

Person

↓

Frame 2

New Person

↓

Frame 3

New Person
```

The application would repeatedly trigger alerts.

ByteTrack assigns persistent IDs.

```
Frame 1

Person

↓

Track ID = 7

↓

Frame 2

Track ID = 7

↓

Frame 3

Track ID = 7
```

Stable IDs make it possible to generate meaningful surveillance events such as:

- ENTER
- EXIT
- TRACK_LOST
- Time spent inside a zone

instead of repeated detections every frame.

---

# Zone Categories

| Category | Purpose | Behaviour |
|-----------|----------|-----------|
| Restricted | Unauthorized presence | Red alert, screenshot, JSON event |
| Warning | Caution area | Orange warning and JSON event |
| Safe | Allowed area | Green indicator and JSON event |

A person may simultaneously occupy multiple zones.

The UI displays only the highest-priority zone while the event engine independently tracks every `(Track ID, Zone ID)` pair.

---

# Project Structure

```
Restricted-Zone-Intrusion-Detector/

│
├── main.py
│
├── config/
│   ├── settings.py
│   └── zones.json
│
├── utils/
│   ├── pose.py
│   ├── event_engine.py
│   └── event_logger.py
│
├── zones/
│   └── zone_manager.py
│
├── captures/
│
├── logs/
│
├── tests/
│
├── yolov8m-pose.pt
│
└── README.md
```

---

# Technologies Used

- Python
- OpenCV
- Ultralytics YOLOv8 Pose
- ByteTrack
- NumPy
- JSON
- Dataclasses

---

# Installation

Clone the repository.

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it.

Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux

```bash
source .venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Place

```
yolov8m-pose.pt
```

inside the project root.

Run the application.

```bash
python main.py
```

---

# Controls

| Key | Action |
|------|--------|
| F | Freeze camera and enter zone setup |
| R | Resume live monitoring |
| 1 | Restricted zone |
| 2 | Warning zone |
| 3 | Safe zone |
| Left Click | Add polygon vertex |
| Right Click | Save polygon |
| N | New zone draft |
| U | Undo last vertex |
| C | Clear draft |
| X | Delete latest saved zone |
| S | Save zones |
| L | Load saved zones |
| H | Toggle help |
| M | Toggle fullscreen |
| Q | Quit |

---

# Outputs

## Event Log

```
logs/zone_events.jsonl
```

Each line contains one JSON object including:

- Event type
- Track ID
- Zone ID
- Zone name
- Zone category
- Timestamp
- Duration
- Evidence filename

---

## Screenshots

```
captures/
```

A clean, unannotated frame is saved whenever a person ENTERS a restricted zone.

---

## Saved Zones

```
config/zones.json
```

Polygon zones can be saved and reloaded.

The application validates the camera resolution before loading because zone coordinates depend on image dimensions.

---

# Validation

Run automated tests.

```bash
python -m unittest discover -s tests -v
```

Manual validation:

- Draw one zone of each category.
- Have multiple people enter and leave independently.
- Verify stable ByteTrack IDs.
- Confirm only transitions generate events.
- Confirm one screenshot per restricted entry.

---

# Engineering Decisions

- Pose estimation instead of bounding-box approximation
- ByteTrack for persistent person identities
- Polygon zones instead of rectangular ROIs
- Confidence-based ankle selection
- Independent state tracking for every `(Track ID, Zone ID)`
- Modular architecture separating inference, geometry, logging, and event generation
- JSONL append-only logging
- Camera-resolution validation for saved zones

---

# Current Limitations

- ByteTrack IDs may change after long occlusions.
- Zone coordinates depend on camera position and resolution.
- The system performs intrusion detection, **not person identification**.
- Performance depends on available hardware and YOLO model size.
- No multi-camera support yet.

---

# Future Improvements

- RTSP/IP camera support
- Multi-camera surveillance
- Homography-based perspective correction
- Person re-identification (ReID)
- Database-backed event storage
- Web dashboard
- Docker deployment
- Email/SMS alert integration

---

# Key Technical Concepts Demonstrated

- Real-time computer vision
- Human pose estimation
- Multi-object tracking
- Geometric point-in-polygon testing
- State-machine design
- Event-driven architecture
- Confidence-based filtering
- Modular software engineering
- JSON event persistence
- OpenCV visualization

---

# Acknowledgements

- Ultralytics YOLOv8
- ByteTrack
- OpenCV
- NumPy

---

# License

This project is released under the MIT License.