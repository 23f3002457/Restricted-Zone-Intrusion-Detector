"""Central configuration for the intrusion-detection application."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

WINDOW_NAME = "Restricted Zone Intrusion Detector"
MODEL_PATH = PROJECT_ROOT / "yolov8m-pose.pt"
TRACKER_CONFIG = "bytetrack.yaml"

ANKLE_CONFIDENCE_THRESHOLD = 0.50
TRACK_MISSING_TIMEOUT_SECONDS = 3.0

ZONE_CONFIG_PATH = PROJECT_ROOT / "config" / "zones.json"
EVENT_LOG_PATH = PROJECT_ROOT / "logs" / "zone_events.jsonl"
SCREENSHOT_DIRECTORY = PROJECT_ROOT / "captures"

ZONE_CATEGORY_ORDER = ("restricted", "warning", "safe")

# OpenCV uses BGR color ordering, not RGB.
ZONE_COLORS = {
    "restricted": (0, 0, 255),
    "warning": (0, 165, 255),
    "safe": (0, 200, 0),
}

ZONE_CATEGORY_LABELS = {
    "restricted": "RESTRICTED",
    "warning": "WARNING",
    "safe": "SAFE",
}

PERSON_COLORS = {
    "clear": (0, 255, 0),
    "restricted": (0, 0, 255),
    "warning": (0, 165, 255),
    "safe": (0, 200, 0),
    "unknown": (180, 0, 180),
}
