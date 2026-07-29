"""AI-based restricted-zone intrusion detection using YOLO Pose and ByteTrack."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import time

import cv2
import numpy as np
from ultralytics import YOLO

from config.settings import (
    ANKLE_CONFIDENCE_THRESHOLD,
    EVENT_LOG_PATH,
    MODEL_PATH,
    PERSON_COLORS,
    SCREENSHOT_DIRECTORY,
    TRACKER_CONFIG,
    TRACK_MISSING_TIMEOUT_SECONDS,
    WINDOW_NAME,
    ZONE_CATEGORY_LABELS,
    ZONE_CATEGORY_ORDER,
    ZONE_COLORS,
    ZONE_CONFIG_PATH,
)
from utils.event_engine import ZoneEvent, ZoneEventEngine
from utils.event_logger import EventLogger
from utils.pose import get_pose_based_ground_point
from zones.zone_manager import Zone, ZoneManager


ZONE_PRIORITY = {"restricted": 3, "warning": 2, "safe": 1}


@dataclass
class ApplicationState:
    """UI state that is shared with the OpenCV mouse callback."""

    zone_manager: ZoneManager
    is_frozen: bool = False
    frozen_frame: np.ndarray | None = None
    show_help: bool = False
    is_fullscreen: bool = False


def find_available_cameras(max_cameras: int = 5) -> list[int]:
    """Return indexes for cameras OpenCV can open."""

    available_cameras = []
    for camera_index in range(max_cameras):
        capture = cv2.VideoCapture(camera_index)
        if capture.isOpened():
            available_cameras.append(camera_index)
        capture.release()

    return available_cameras


def mouse_callback(event: int, x: int, y: int, _flags: int, state: ApplicationState) -> None:
    """Collect polygon vertices only while the camera is frozen for setup."""

    if not state.is_frozen:
        return

    point = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        state.zone_manager.add_draft_point(point)
        print(f"Draft point added: {point}")
    elif event == cv2.EVENT_RBUTTONDOWN:
        zone = state.zone_manager.complete_draft()
        if zone is None:
            print("A zone needs at least three points before it can be saved.")
        else:
            print(f"Saved {zone.name} as a {zone.category} zone.")


def current_timestamp() -> str:
    """Create an ISO timestamp suitable for human inspection and JSON logs."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_person_zone_status(
    ground_contact_point: tuple[int, int] | None,
    zones_at_point: list[Zone],
) -> tuple[str, tuple[int, int, int]]:
    """Choose one display state while preserving all zone events internally."""

    if ground_contact_point is None:
        return "NO ANKLE", PERSON_COLORS["unknown"]

    if not zones_at_point:
        return "CLEAR", PERSON_COLORS["clear"]

    highest_priority_zone = max(
        zones_at_point,
        key=lambda zone: ZONE_PRIORITY[zone.category],
    )
    category_label = ZONE_CATEGORY_LABELS[highest_priority_zone.category]
    return category_label, PERSON_COLORS[highest_priority_zone.category]


def draw_person(
    frame: np.ndarray,
    bounding_box: tuple[int, int, int, int],
    track_id: int | None,
    left_ankle: tuple[int, int] | None,
    right_ankle: tuple[int, int] | None,
    ground_contact_point: tuple[int, int] | None,
    status_label: str,
    box_color: tuple[int, int, int],
) -> None:
    """Render one person and its pose-based ground contact point."""

    x1, y1, x2, y2 = bounding_box

    if left_ankle is not None:
        cv2.circle(frame, left_ankle, 5, (0, 0, 255), -1)
    if right_ankle is not None:
        cv2.circle(frame, right_ankle, 5, (255, 0, 0), -1)
    if ground_contact_point is not None:
        cv2.drawMarker(
            frame,
            ground_contact_point,
            (0, 255, 255),
            cv2.MARKER_CROSS,
            14,
            2,
        )

    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    track_label = f"ID {track_id}" if track_id is not None else "ID pending"
    label = f"{track_label} | {status_label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    text_thickness = 1
    (label_width, label_height), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
    label_left = x1 + 4
    label_baseline = min(y2 - 6, y1 + label_height + 8)
    label_right = min(frame.shape[1] - 1, label_left + label_width + 8)

    # Keep this compact label inside the detection box, below the top HUD.
    cv2.rectangle(
        frame,
        (label_left - 3, y1 + 3),
        (label_right, label_baseline + 4),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        label,
        (label_left, label_baseline),
        font,
        font_scale,
        box_color,
        text_thickness,
    )


def draw_panel(
    frame: np.ndarray,
    lines: list[str],
    origin: tuple[int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.46,
) -> None:
    """Draw a compact, translucent status panel on the OpenCV window."""

    if not lines:
        return

    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    line_height = 20
    padding = 8
    widths = [cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines]
    panel_width = max(widths) + 2 * padding
    panel_height = line_height * len(lines) + 2 * padding

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_width, y + panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
    cv2.rectangle(frame, (x, y), (x + panel_width, y + panel_height), (180, 180, 180), 1)

    for line_index, line in enumerate(lines):
        baseline_y = y + padding + 14 + line_index * line_height
        cv2.putText(frame, line, (x + padding, baseline_y), font, font_scale, text_color, thickness)


def draw_dashboard(
    frame: np.ndarray,
    state: ApplicationState,
    event_engine: ZoneEventEngine,
    fps: float,
) -> None:
    """Show mode, zone, tracking, and event statistics without a GUI toolkit."""

    zone_counts = state.zone_manager.category_counts()
    statistics = event_engine.statistics()
    event_counts = statistics["event_counts"]
    active_by_category = statistics["active_by_category"]
    mode = "ZONE SETUP (FROZEN)" if state.is_frozen else "LIVE MONITORING"

    dashboard_lines = [
        (
            f"{mode} | {fps:.1f} FPS | Tracks: {statistics['known_tracks']} | "
            f"Zones R:{zone_counts['restricted']} W:{zone_counts['warning']} S:{zone_counts['safe']}"
        ),
        (
            f"Active R:{active_by_category.get('restricted', 0)} "
            f"W:{active_by_category.get('warning', 0)} | "
            f"In:{event_counts.get('ENTER', 0)} Out:{event_counts.get('EXIT', 0)} | "
            f"Avg: {statistics['average_duration_seconds']:.1f}s | H: help"
        ),
    ]
    draw_panel(frame, dashboard_lines, (15, 15))

    if state.is_frozen:
        control_lines = [
            f"SETUP: drawing {ZONE_CATEGORY_LABELS[state.zone_manager.active_category]} | "
            "1/2/3 category | Left click add | Right click save",
            "N new | U undo | C clear draft | X delete latest zone | R live",
            "S save | L load | H hide help | M full-screen | Q quit",
        ]
    elif state.show_help:
        control_lines = [
            "F setup zones | S save | L load | M full-screen | Q quit",
            "Yellow cross = ankle ground point | Red zone = restricted alert | H hide help",
        ]
    else:
        control_lines = []

    if control_lines:
        frame_height = frame.shape[0]
        control_height = 20 * len(control_lines) + 16
        draw_panel(frame, control_lines, (15, max(15, frame_height - control_height - 15)))


def report_events(
    events: list[ZoneEvent],
    logger: EventLogger,
    raw_camera_frame: np.ndarray,
) -> None:
    """Persist each event with a clean camera frame and print its summary."""

    for event in events:
        record = logger.record(event, raw_camera_frame)
        screenshot_note = ""
        if record["evidence_filename"]:
            screenshot_note = f" | evidence: {record['evidence_filename']}"
        print(event.describe() + screenshot_note)


def handle_keyboard(
    key: int,
    state: ApplicationState,
    event_engine: ZoneEventEngine,
    current_frame: np.ndarray,
    frame_size: tuple[int, int],
) -> bool:
    """Apply keyboard controls and return False when the application should quit."""

    now = time.monotonic()
    zone_manager = state.zone_manager

    if key == ord("q"):
        return False

    if key == ord("h"):
        state.show_help = not state.show_help
    elif key == ord("m"):
        state.is_fullscreen = not state.is_fullscreen
        display_mode = cv2.WINDOW_FULLSCREEN if state.is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, display_mode)
        print("Full-screen preview enabled." if state.is_fullscreen else "Windowed preview enabled.")
    elif key == ord("f") and not state.is_frozen:
        state.is_frozen = True
        state.frozen_frame = current_frame.copy()
        zone_manager.clear_draft()
        event_engine.pause(now)
        print("Zone setup started. Existing zones remain active until replaced or deleted.")
    elif key == ord("r") and state.is_frozen:
        state.is_frozen = False
        state.frozen_frame = None
        event_engine.resume(now)
        print("Live monitoring resumed.")
    elif key in (ord("1"), ord("2"), ord("3")) and state.is_frozen:
        category = ZONE_CATEGORY_ORDER[key - ord("1")]
        zone_manager.set_active_category(category)
        print(f"Active zone category: {category}")
    elif key == ord("n") and state.is_frozen:
        zone_manager.clear_draft()
        print("New zone draft started.")
    elif key == ord("u") and state.is_frozen:
        if zone_manager.undo_draft_point():
            print("Removed the last draft point.")
    elif key == ord("c") and state.is_frozen:
        zone_manager.clear_draft()
        print("Cleared the current zone draft.")
    elif key == ord("x") and state.is_frozen:
        removed_zone = zone_manager.remove_last_zone()
        if removed_zone is None:
            print("No saved zone is available to delete.")
        else:
            print(f"Deleted {removed_zone.name}.")
    elif key == ord("s"):
        zone_manager.save(ZONE_CONFIG_PATH, frame_size)
        print(f"Saved {len(zone_manager.zones)} zone(s) to {ZONE_CONFIG_PATH}.")
    elif key == ord("l"):
        try:
            zone_count = zone_manager.load(ZONE_CONFIG_PATH, frame_size)
            print(f"Loaded {zone_count} zone(s) from {ZONE_CONFIG_PATH}.")
        except FileNotFoundError:
            print(f"No saved zone file found at {ZONE_CONFIG_PATH}.")
        except (ValueError, json.JSONDecodeError) as error:
            print(f"Could not load zones: {error}")

    return True


def main() -> None:
    """Run the webcam surveillance application."""

    print("Loading YOLO Pose model...")
    model = YOLO(str(MODEL_PATH))
    print("YOLO Pose model loaded.")

    available_cameras = find_available_cameras()
    print("Available cameras:", available_cameras)
    if not available_cameras:
        print("No camera found.")
        return

    capture = cv2.VideoCapture(available_cameras[0])
    if not capture.isOpened():
        print("Could not open the selected camera.")
        return

    state = ApplicationState(zone_manager=ZoneManager())
    event_engine = ZoneEventEngine(TRACK_MISSING_TIMEOUT_SECONDS)
    event_logger = EventLogger(EVENT_LOG_PATH, SCREENSHOT_DIRECTORY)
    fps = 0.0
    previous_frame_time = time.monotonic()

    # WINDOW_NORMAL lets the camera image scale when the user resizes/maximizes.
    # KEEPRATIO avoids stretching people or shifting zone geometry visually.
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, 960, 720)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback, state)

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Failed to read a camera frame.")
                break

            now = time.monotonic()
            frame_interval = now - previous_frame_time
            if frame_interval > 0:
                instantaneous_fps = 1.0 / frame_interval
                fps = instantaneous_fps if fps == 0 else 0.9 * fps + 0.1 * instantaneous_fps
            previous_frame_time = now

            event_engine.reconcile_zone_ids(state.zone_manager.zone_ids())
            frame_events: list[ZoneEvent] = []

            if state.is_frozen:
                if state.frozen_frame is None:
                    state.frozen_frame = frame.copy()
                display_frame = state.frozen_frame.copy()
                state.zone_manager.draw(display_frame)
            else:
                # Ultralytics runs YOLO Pose first, then ByteTrack assigns IDs.
                results = model.track(
                    frame,
                    persist=True,
                    tracker=TRACKER_CONFIG,
                    verbose=False,
                )
                display_frame = frame.copy()
                state.zone_manager.draw(display_frame)

                result = results[0]
                has_pose_keypoints = (
                    result.keypoints is not None
                    and result.keypoints.conf is not None
                    and len(result.keypoints.xy) == len(result.boxes)
                )

                for person_index, box in enumerate(result.boxes):
                    class_id = int(box.cls[0])
                    if model.names[class_id] != "person":
                        continue

                    track_id = int(box.id[0]) if box.id is not None else None
                    bounding_box = tuple(map(int, box.xyxy[0]))

                    left_ankle = None
                    right_ankle = None
                    ground_contact_point = None
                    if has_pose_keypoints:
                        person_keypoints = result.keypoints.xy[person_index].cpu().numpy()
                        keypoint_confidences = result.keypoints.conf[person_index].cpu().numpy()
                        left_ankle, right_ankle, ground_contact_point = (
                            get_pose_based_ground_point(
                                person_keypoints,
                                keypoint_confidences,
                                ANKLE_CONFIDENCE_THRESHOLD,
                            )
                        )

                    # Keep a visible person alive even if this frame lacks ankles.
                    event_engine.record_track_seen(track_id, now)
                    zone_memberships = state.zone_manager.memberships_for_point(
                        ground_contact_point
                    )
                    zones_at_point = [
                        zone for zone, is_inside in zone_memberships if is_inside
                    ]

                    if ground_contact_point is not None:
                        frame_events.extend(
                            event_engine.update_track(
                                track_id,
                                zone_memberships,
                                now,
                                current_timestamp(),
                            )
                        )

                    status_label, box_color = get_person_zone_status(
                        ground_contact_point,
                        zones_at_point,
                    )
                    draw_person(
                        display_frame,
                        bounding_box,
                        track_id,
                        left_ankle,
                        right_ankle,
                        ground_contact_point,
                        status_label,
                        box_color,
                    )

                frame_events.extend(
                    event_engine.expire_missing_tracks(now, current_timestamp())
                )

            draw_dashboard(display_frame, state, event_engine, fps)
            # Evidence uses the original camera frame; UI annotations stay live-only.
            report_events(frame_events, event_logger, frame)
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            frame_size = (frame.shape[1], frame.shape[0])
            if not handle_keyboard(key, state, event_engine, frame, frame_size):
                break

    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
