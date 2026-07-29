"""Deterministic tests for zones, event transitions, and evidence logging."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utils.event_engine import ZoneEvent, ZoneEventEngine
from utils.event_logger import EventLogger
from zones.zone_manager import Zone, ZoneManager


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ZoneManagerTests(unittest.TestCase):
    def test_multiple_category_memberships(self) -> None:
        manager = ZoneManager()
        manager.zones = [
            Zone("zone_1", "Zone 1", "restricted", [(0, 0), (100, 0), (100, 100), (0, 100)]),
            Zone("zone_2", "Zone 2", "warning", [(50, 50), (150, 50), (150, 150), (50, 150)]),
        ]

        zone_names = {zone.name for zone in manager.zones_at_point((75, 75))}

        self.assertEqual(zone_names, {"Zone 1", "Zone 2"})

    def test_saved_zone_requires_matching_camera_resolution(self) -> None:
        manager = ZoneManager()
        manager.add_draft_point((0, 0))
        manager.add_draft_point((100, 0))
        manager.add_draft_point((100, 100))
        manager.complete_draft()

        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            zone_file = Path(directory) / "zones.json"
            manager.save(zone_file, (640, 480))

            loaded_manager = ZoneManager()
            self.assertEqual(loaded_manager.load(zone_file, (640, 480)), 1)
            with self.assertRaises(ValueError):
                loaded_manager.load(zone_file, (1280, 720))


class ZoneEventEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.zone = Zone(
            "zone_1",
            "Zone 1",
            "restricted",
            [(0, 0), (100, 0), (100, 100), (0, 100)],
        )

    def test_entry_then_exit_emits_one_event_each(self) -> None:
        engine = ZoneEventEngine(missing_track_timeout_seconds=3.0)

        self.assertEqual(engine.update_track(4, [(self.zone, False)], 0.0, "t0"), [])
        enter_events = engine.update_track(4, [(self.zone, True)], 1.0, "t1")
        exit_events = engine.update_track(4, [(self.zone, False)], 6.0, "t6")

        self.assertEqual([event.event_type for event in enter_events], ["ENTER"])
        self.assertEqual([event.event_type for event in exit_events], ["EXIT"])
        self.assertEqual(exit_events[0].duration_seconds, 5.0)

    def test_visible_track_with_missing_ankles_does_not_exit(self) -> None:
        engine = ZoneEventEngine(missing_track_timeout_seconds=3.0)
        engine.update_track(4, [(self.zone, True)], 0.0, "t0")

        # The person remains visible but has no reliable ankle for this frame.
        engine.record_track_seen(4, 2.0)
        self.assertEqual(engine.expire_missing_tracks(4.0, "t4"), [])

    def test_lost_track_is_not_mislabelled_as_exit(self) -> None:
        engine = ZoneEventEngine(missing_track_timeout_seconds=3.0)
        engine.update_track(4, [(self.zone, True)], 0.0, "t0")

        events = engine.expire_missing_tracks(3.1, "t3")

        self.assertEqual([event.event_type for event in events], ["TRACK_LOST"])
        self.assertEqual(events[0].zone_category, "restricted")


class EventLoggerTests(unittest.TestCase):
    def test_restricted_entry_creates_json_record_and_screenshot(self) -> None:
        event = ZoneEvent(
            event_type="ENTER",
            track_id=7,
            zone_id="zone_1",
            zone_name="Zone 1",
            zone_category="restricted",
            occurred_at=datetime.now().isoformat(),
        )

        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            logger = EventLogger(root / "events.jsonl", root / "captures")
            record = logger.record(event, np.zeros((50, 50, 3), dtype=np.uint8))

            self.assertIsNotNone(record["evidence_filename"])
            self.assertTrue((root / "captures" / record["evidence_filename"]).is_file())
            log_record = json.loads((root / "events.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(log_record["event_type"], "ENTER")
            self.assertEqual(log_record["evidence_filename"], record["evidence_filename"])


if __name__ == "__main__":
    unittest.main()
