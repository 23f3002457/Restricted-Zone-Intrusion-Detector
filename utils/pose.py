"""Pose-keypoint helpers used by the live surveillance pipeline."""

from __future__ import annotations

import numpy as np


LEFT_ANKLE_INDEX = 15
RIGHT_ANKLE_INDEX = 16


def get_pose_based_ground_point(
    keypoint_coordinates: np.ndarray,
    keypoint_confidences: np.ndarray,
    confidence_threshold: float,
) -> tuple[
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[int, int] | None,
]:
    """Return reliable ankle points and a ground-contact point for one person.

    The ground-contact point is the midpoint of both reliable ankles. If just one
    ankle is reliable, it is used directly. No bounding-box approximation is used.
    """

    reliable_ankles = []
    ankle_points: dict[str, tuple[int, int] | None] = {}

    for ankle_name, ankle_index in (
        ("left", LEFT_ANKLE_INDEX),
        ("right", RIGHT_ANKLE_INDEX),
    ):
        ankle_confidence = float(keypoint_confidences[ankle_index])
        if ankle_confidence < confidence_threshold:
            ankle_points[ankle_name] = None
            continue

        ankle_x, ankle_y = keypoint_coordinates[ankle_index]
        ankle_point = (int(round(float(ankle_x))), int(round(float(ankle_y))))
        ankle_points[ankle_name] = ankle_point
        reliable_ankles.append(ankle_point)

    if not reliable_ankles:
        return ankle_points["left"], ankle_points["right"], None

    ground_point = (
        round(sum(point[0] for point in reliable_ankles) / len(reliable_ankles)),
        round(sum(point[1] for point in reliable_ankles) / len(reliable_ankles)),
    )
    return ankle_points["left"], ankle_points["right"], ground_point
