"""JSON event logging and evidence screenshot capture."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from utils.event_engine import ZoneEvent


class EventLogger:
    """Persist surveillance events without logging repeated per-frame detections."""

    def __init__(self, log_path: Path, screenshot_directory: Path) -> None:
        self.log_path = log_path
        self.screenshot_directory = screenshot_directory
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.screenshot_directory.mkdir(parents=True, exist_ok=True)

    def record(self, event: ZoneEvent, raw_camera_frame: np.ndarray) -> dict:
        record = event.as_dict()
        record["evidence_filename"] = None

        if event.event_type == "ENTER" and event.zone_category == "restricted":
            evidence_path = self._save_screenshot(event, raw_camera_frame)
            if evidence_path is not None:
                record["evidence_filename"] = evidence_path.name

        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record) + "\n")

        return record

    def _save_screenshot(self, event: ZoneEvent, frame: np.ndarray) -> Path | None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{timestamp}_{event.zone_id}_id{event.track_id}_enter.jpg"
        screenshot_path = self.screenshot_directory / filename

        if not cv2.imwrite(str(screenshot_path), frame):
            return None

        return screenshot_path
