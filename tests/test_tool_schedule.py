from datetime import time

import pytest

from app.tools.errors import ToolInputError
from app.tools.schedule import ScheduleEventInput, create_wedding_schedule


def test_create_schedule_places_sequential_events_back_to_back() -> None:
    events = [
        ScheduleEventInput(name="Nalangu", day=1, duration_minutes=60),
        ScheduleEventInput(name="Dinner", day=1, duration_minutes=90),
    ]

    schedule = create_wedding_schedule(wedding_duration_days=1, events=events, default_start_time=time(18, 0))

    assert [e.name for e in schedule.events] == ["Nalangu", "Dinner"]
    assert schedule.events[0].start_time == time(18, 0)
    assert schedule.events[0].end_time == time(19, 0)
    assert schedule.events[1].start_time == time(19, 0)
    assert schedule.events[1].end_time == time(20, 30)


def test_create_schedule_honors_preferred_start_time() -> None:
    events = [
        ScheduleEventInput(name="Muhurtham", day=1, duration_minutes=30, preferred_start_time=time(7, 0)),
    ]

    schedule = create_wedding_schedule(wedding_duration_days=1, events=events)

    assert schedule.events[0].start_time == time(7, 0)
    assert schedule.events[0].end_time == time(7, 30)


def test_create_schedule_spans_multiple_days_independently() -> None:
    events = [
        ScheduleEventInput(name="Day 1 event", day=1, duration_minutes=60),
        ScheduleEventInput(name="Day 2 event", day=2, duration_minutes=60),
    ]

    schedule = create_wedding_schedule(wedding_duration_days=2, events=events, default_start_time=time(9, 0))

    day_1 = next(e for e in schedule.events if e.day == 1)
    day_2 = next(e for e in schedule.events if e.day == 2)
    assert day_1.start_time == time(9, 0)
    assert day_2.start_time == time(9, 0)


def test_create_schedule_sorts_output_across_days_regardless_of_input_order() -> None:
    events = [
        ScheduleEventInput(name="Day 2 event", day=2, duration_minutes=30),
        ScheduleEventInput(name="Day 1 event", day=1, duration_minutes=30),
    ]

    schedule = create_wedding_schedule(wedding_duration_days=2, events=events)

    assert [e.name for e in schedule.events] == ["Day 1 event", "Day 2 event"]


def test_create_schedule_rejects_overlapping_preferred_time() -> None:
    events = [
        ScheduleEventInput(name="First", day=1, duration_minutes=120, preferred_start_time=time(9, 0)),
        ScheduleEventInput(name="Second", day=1, duration_minutes=30, preferred_start_time=time(10, 0)),
    ]

    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=1, events=events)


def test_create_schedule_rejects_day_out_of_range() -> None:
    events = [ScheduleEventInput(name="Event", day=3, duration_minutes=30)]

    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=2, events=events)


def test_create_schedule_rejects_non_positive_duration() -> None:
    events = [ScheduleEventInput(name="Event", day=1, duration_minutes=0)]

    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=1, events=events)


def test_create_schedule_rejects_empty_events() -> None:
    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=1, events=[])


def test_create_schedule_rejects_non_positive_duration_days() -> None:
    events = [ScheduleEventInput(name="Event", day=1, duration_minutes=30)]

    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=0, events=events)


def test_create_schedule_rejects_blank_event_name() -> None:
    events = [ScheduleEventInput(name="  ", day=1, duration_minutes=30)]

    with pytest.raises(ToolInputError):
        create_wedding_schedule(wedding_duration_days=1, events=events)
