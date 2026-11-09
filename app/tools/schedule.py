"""Tool: create_wedding_schedule."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta

from app.tools.errors import ToolInputError

DEFAULT_DAY_START_TIME = time(9, 0)


@dataclass(frozen=True)
class ScheduleEventInput:
    name: str
    day: int
    duration_minutes: int
    preferred_start_time: time | None = None


@dataclass(frozen=True)
class ScheduledEvent:
    name: str
    day: int
    start_time: time
    end_time: time


@dataclass(frozen=True)
class WeddingSchedule:
    wedding_duration_days: int
    events: list[ScheduledEvent]


def _add_minutes(start: time, minutes: int) -> time:
    return (datetime.combine(datetime.min, start) + timedelta(minutes=minutes)).time()


def create_wedding_schedule(
    wedding_duration_days: int,
    events: list[ScheduleEventInput],
    default_start_time: time = DEFAULT_DAY_START_TIME,
) -> WeddingSchedule:
    """Build a day-by-day schedule from a list of events.

    Events are placed in the order given, one day's events after another.
    An event without preferred_start_time starts when the previous event on
    that day ended (or at default_start_time, if it's the first event that
    day). An event with preferred_start_time starts exactly there, as long as
    it doesn't start before the previous event on that day ended; otherwise a
    ToolInputError is raised. Callers should list each day's events in the
    chronological order they should happen — the result is also sorted by
    (day, start_time) for convenience, but is not re-sequenced to resolve
    out-of-order input.
    """
    if wedding_duration_days <= 0:
        raise ToolInputError("wedding_duration_days must be a positive integer")
    if not events:
        raise ToolInputError("events must not be empty")

    day_cursors: dict[int, time] = {}
    scheduled: list[ScheduledEvent] = []

    for event in events:
        if not event.name.strip():
            raise ToolInputError("event name must not be empty")
        if not (1 <= event.day <= wedding_duration_days):
            raise ToolInputError(
                f"event '{event.name}' has day {event.day}, outside "
                f"wedding_duration_days={wedding_duration_days}"
            )
        if event.duration_minutes <= 0:
            raise ToolInputError(f"event '{event.name}' duration_minutes must be positive")

        previous_end = day_cursors.get(event.day)
        if event.preferred_start_time is not None:
            start_time = event.preferred_start_time
            if previous_end is not None and start_time < previous_end:
                raise ToolInputError(
                    f"event '{event.name}' preferred_start_time {start_time} conflicts with "
                    f"an earlier event ending at {previous_end} on day {event.day}"
                )
        else:
            start_time = previous_end if previous_end is not None else default_start_time

        end_time = _add_minutes(start_time, event.duration_minutes)
        day_cursors[event.day] = end_time

        scheduled.append(ScheduledEvent(name=event.name, day=event.day, start_time=start_time, end_time=end_time))

    scheduled.sort(key=lambda scheduled_event: (scheduled_event.day, scheduled_event.start_time))
    return WeddingSchedule(wedding_duration_days=wedding_duration_days, events=scheduled)
