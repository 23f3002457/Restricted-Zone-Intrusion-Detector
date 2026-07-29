"""Polygon zone storage, rendering, and persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from config.settings import (
    ZONE_CATEGORY_LABELS,
    ZONE_CATEGORY_ORDER,
    ZONE_COLORS,
)


@dataclass
class Zone:
    """One named polygon in the camera coordinate system."""

    zone_id: str
    name: str
    category: str
    points: list[tuple[int, int]]

    @property
    def contour(self) -> np.ndarray:
        """Return the point layout required by OpenCV polygon functions."""

        return np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))

    def to_dict(self) -> dict:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "category": self.category,
            "points": self.points,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        category = data["category"]
        if category not in ZONE_CATEGORY_ORDER:
            raise ValueError(f"Unsupported zone category: {category}")

        points = [tuple(map(int, point)) for point in data["points"]]
        if len(points) < 3:
            raise ValueError("A zone needs at least three polygon vertices.")

        return cls(
            zone_id=str(data["zone_id"]),
            name=str(data["name"]),
            category=category,
            points=points,
        )


class ZoneManager:
    """Owns saved zones and the polygon currently being drawn."""

    def __init__(self) -> None:
        self.zones: list[Zone] = []
        self.draft_points: list[tuple[int, int]] = []
        self.active_category = "restricted"
        self._next_zone_number = 1

    def set_active_category(self, category: str) -> None:
        if category not in ZONE_CATEGORY_ORDER:
            raise ValueError(f"Unsupported zone category: {category}")

        self.active_category = category

    def add_draft_point(self, point: tuple[int, int]) -> None:
        self.draft_points.append(point)

    def undo_draft_point(self) -> bool:
        if not self.draft_points:
            return False

        self.draft_points.pop()
        return True

    def clear_draft(self) -> None:
        self.draft_points.clear()

    def complete_draft(self) -> Zone | None:
        """Save the current draft as a zone when it forms a valid polygon."""

        if len(self.draft_points) < 3:
            return None

        zone_number = self._next_zone_number
        zone = Zone(
            zone_id=f"zone_{zone_number}",
            name=f"Zone {zone_number}",
            category=self.active_category,
            points=self.draft_points.copy(),
        )
        self.zones.append(zone)
        self._next_zone_number += 1
        self.clear_draft()
        return zone

    def remove_last_zone(self) -> Zone | None:
        if not self.zones:
            return None

        return self.zones.pop()

    def zone_ids(self) -> set[str]:
        return {zone.zone_id for zone in self.zones}

    def category_counts(self) -> dict[str, int]:
        return {
            category: sum(zone.category == category for zone in self.zones)
            for category in ZONE_CATEGORY_ORDER
        }

    def memberships_for_point(
        self,
        point: tuple[int, int] | None,
    ) -> list[tuple[Zone, bool]]:
        """Return inside/outside membership for every saved zone."""

        if point is None:
            return []

        memberships = []
        for zone in self.zones:
            is_inside = cv2.pointPolygonTest(zone.contour, point, False) >= 0
            memberships.append((zone, is_inside))

        return memberships

    def zones_at_point(self, point: tuple[int, int] | None) -> list[Zone]:
        return [
            zone
            for zone, is_inside in self.memberships_for_point(point)
            if is_inside
        ]

    def draw(self, frame: np.ndarray) -> None:
        """Draw translucent saved zones and the in-progress polygon."""

        if self.zones:
            overlay = frame.copy()
            for zone in self.zones:
                cv2.fillPoly(overlay, [zone.contour], ZONE_COLORS[zone.category])

            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

            for zone in self.zones:
                color = ZONE_COLORS[zone.category]
                cv2.polylines(frame, [zone.contour], True, color, 2)
                self._draw_zone_label(frame, zone, color)

        self._draw_draft(frame)

    def save(self, file_path: Path, frame_size: tuple[int, int]) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "frame_size": list(frame_size),
            "zones": [zone.to_dict() for zone in self.zones],
        }
        file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, file_path: Path, expected_frame_size: tuple[int, int]) -> int:
        """Load zones from disk and return the number restored."""

        data = json.loads(file_path.read_text(encoding="utf-8"))
        saved_frame_size = tuple(data.get("frame_size", []))
        if saved_frame_size and saved_frame_size != expected_frame_size:
            raise ValueError(
                "Saved zones were created for "
                f"{saved_frame_size}, but the active camera uses {expected_frame_size}."
            )

        loaded_zones = [Zone.from_dict(item) for item in data.get("zones", [])]

        self.zones = loaded_zones
        self.clear_draft()
        self._next_zone_number = self._get_next_zone_number()
        return len(self.zones)

    def _get_next_zone_number(self) -> int:
        numbers = []
        for zone in self.zones:
            if zone.zone_id.startswith("zone_"):
                suffix = zone.zone_id.removeprefix("zone_")
                if suffix.isdigit():
                    numbers.append(int(suffix))

        return max(numbers, default=0) + 1

    def _draw_zone_label(
        self,
        frame: np.ndarray,
        zone: Zone,
        color: tuple[int, int, int],
    ) -> None:
        x, y, _, _ = cv2.boundingRect(zone.contour)
        label = f"{zone.name} | {ZONE_CATEGORY_LABELS[zone.category]}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.38
        thickness = 1
        (label_width, label_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
        label_x = x
        label_y = max(label_height + 5, y - 5)

        cv2.rectangle(
            frame,
            (label_x - 3, label_y - label_height - 4),
            (label_x + label_width + 4, label_y + 4),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (label_x, label_y),
            font,
            font_scale,
            color,
            thickness,
        )

    def _draw_draft(self, frame: np.ndarray) -> None:
        if not self.draft_points:
            return

        color = ZONE_COLORS[self.active_category]
        for point in self.draft_points:
            cv2.circle(frame, point, 5, color, -1)

        if len(self.draft_points) > 1:
            draft_contour = np.array(self.draft_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [draft_contour], False, color, 2)
