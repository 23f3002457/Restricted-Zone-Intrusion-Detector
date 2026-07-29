"""Track-aware zone ENTER/EXIT event generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable

from zones.zone_manager import Zone


@dataclass(frozen=True)
class ZoneEvent:
    """A single meaningful surveillance state transition."""

    event_type: str
    track_id: int
    zone_id: str
    zone_name: str
    zone_category: str
    occurred_at: str
    duration_seconds: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        message = (
            f"{self.event_type} | ID {self.track_id} | "
            f"{self.zone_name} ({self.zone_category})"
        )
        if self.duration_seconds is not None:
            message += f" | duration {self.duration_seconds:.1f}s"
        return message


@dataclass
class _ZonePresence:
    inside: bool
    zone_name: str
    zone_category: str
    entered_at: float | None = None


class ZoneEventEngine:
    """Maintains zone state independently for every tracked person."""

    def __init__(self, missing_track_timeout_seconds: float) -> None:
        self.missing_track_timeout_seconds = missing_track_timeout_seconds
        self._states: dict[tuple[int, str], _ZonePresence] = {}
        self._track_last_seen: dict[int, float] = {}
        self._event_counts: Counter[str] = Counter()
        self._completed_durations: list[float] = []
        self._paused_at: float | None = None

    def record_track_seen(self, track_id: int | None, now: float) -> None:
        if track_id is not None:
            self._track_last_seen[track_id] = now

    def update_track(
        self,
        track_id: int | None,
        zone_memberships: Iterable[tuple[Zone, bool]],
        now: float,
        occurred_at: str,
    ) -> list[ZoneEvent]:
        """Update one tracked person using ankle-based zone memberships."""

        if track_id is None:
            return []

        self.record_track_seen(track_id, now)
        events = []

        for zone, is_inside in zone_memberships:
            state_key = (track_id, zone.zone_id)
            state = self._states.get(state_key)

            if state is None:
                state = _ZonePresence(
                    inside=is_inside,
                    zone_name=zone.name,
                    zone_category=zone.category,
                    entered_at=now if is_inside else None,
                )
                self._states[state_key] = state
                if is_inside:
                    events.append(self._create_event("ENTER", track_id, zone, occurred_at))
                continue

            state.zone_name = zone.name
            state.zone_category = zone.category

            if not state.inside and is_inside:
                state.inside = True
                state.entered_at = now
                events.append(self._create_event("ENTER", track_id, zone, occurred_at))
            elif state.inside and not is_inside:
                duration = self._get_duration(now, state.entered_at)
                state.inside = False
                state.entered_at = None
                self._completed_durations.append(duration)
                events.append(
                    self._create_event("EXIT", track_id, zone, occurred_at, duration)
                )

        self._event_counts.update(event.event_type for event in events)
        return events

    def expire_missing_tracks(self, now: float, occurred_at: str) -> list[ZoneEvent]:
        """Close stale state without claiming an observed physical exit."""

        if self._paused_at is not None:
            return []

        stale_track_ids = {
            track_id
            for track_id, last_seen in self._track_last_seen.items()
            if now - last_seen >= self.missing_track_timeout_seconds
        }
        events = []

        for track_id in stale_track_ids:
            state_keys = [key for key in self._states if key[0] == track_id]
            for state_key in state_keys:
                state = self._states.pop(state_key)
                if not state.inside:
                    continue

                zone_id = state_key[1]
                events.append(
                    ZoneEvent(
                        event_type="TRACK_LOST",
                        track_id=track_id,
                        zone_id=zone_id,
                        zone_name=state.zone_name,
                        zone_category=state.zone_category,
                        occurred_at=occurred_at,
                        duration_seconds=self._get_duration(now, state.entered_at),
                    )
                )

            self._track_last_seen.pop(track_id, None)

        self._event_counts.update(event.event_type for event in events)
        return events

    def reconcile_zone_ids(self, valid_zone_ids: set[str]) -> None:
        """Discard state for zones removed by the operator."""

        removed_state_keys = [
            state_key
            for state_key in self._states
            if state_key[1] not in valid_zone_ids
        ]
        for state_key in removed_state_keys:
            self._states.pop(state_key, None)

    def pause(self, now: float) -> None:
        if self._paused_at is None:
            self._paused_at = now

    def resume(self, now: float) -> None:
        if self._paused_at is None:
            return

        paused_duration = now - self._paused_at
        self._track_last_seen = {
            track_id: last_seen + paused_duration
            for track_id, last_seen in self._track_last_seen.items()
        }
        for state in self._states.values():
            if state.entered_at is not None:
                state.entered_at += paused_duration

        self._paused_at = None

    def statistics(self) -> dict:
        active_by_category = Counter()
        for state in self._states.values():
            if state.inside:
                active_by_category[state.zone_category] += 1

        average_duration = (
            sum(self._completed_durations) / len(self._completed_durations)
            if self._completed_durations
            else 0.0
        )
        return {
            "event_counts": dict(self._event_counts),
            "active_by_category": dict(active_by_category),
            "average_duration_seconds": average_duration,
            "known_tracks": len(self._track_last_seen),
        }

    @staticmethod
    def _get_duration(now: float, entered_at: float | None) -> float:
        return max(0.0, now - entered_at) if entered_at is not None else 0.0

    @staticmethod
    def _create_event(
        event_type: str,
        track_id: int,
        zone: Zone,
        occurred_at: str,
        duration_seconds: float | None = None,
    ) -> ZoneEvent:
        return ZoneEvent(
            event_type=event_type,
            track_id=track_id,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            zone_category=zone.category,
            occurred_at=occurred_at,
            duration_seconds=duration_seconds,
        )
