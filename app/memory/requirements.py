"""Session-scoped memory of a user's wedding requirements.

This holds plain in-process Python state for the current conversation only —
nothing is written to disk, a database, or any other persistent store, so no
personal information outlives the session/process.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class WeddingRequirementsMemory:
    """Accumulates wedding requirements mentioned across a conversation.

    Call update() with each turn's freshly extracted fields; only non-None
    values overwrite what's remembered, so a later message that doesn't
    repeat the budget (for example) doesn't erase it. selected_options is
    merged key-by-key rather than replaced.
    """

    total_budget: float | None = None
    guest_count: int | None = None
    location: str | None = None
    wedding_date: str | None = None
    style: str | None = None
    food_preference: str | None = None
    duration_days: int | None = None
    cost_per_guest_estimate: float | None = None
    meal_events: int | None = None
    selected_options: dict[str, str] = field(default_factory=dict)

    def update(self, **fields: object) -> None:
        """Merge in newly known fields. Unknown keys and None values are ignored,
        so callers can pass a full requirements dict (including per-turn-only
        fields like needs_rag) without it polluting remembered state.
        """
        known_field_names = {f.name for f in dataclasses.fields(self)}
        for key, value in fields.items():
            if key not in known_field_names or value is None:
                continue
            if key == "selected_options":
                self.selected_options.update(value)
            else:
                setattr(self, key, value)

    def record_selection(self, category: str, value: str) -> None:
        """Remember a previously selected option, e.g. record_selection('venue', 'Grand Hall')."""
        self.selected_options[category] = value

    def to_dict(self) -> dict:
        """A plain dict snapshot, suitable for seeding graph state."""
        return dataclasses.asdict(self)

    def clear(self) -> None:
        """Forget everything remembered so far (e.g. starting a new wedding plan)."""
        for f in dataclasses.fields(self):
            setattr(self, f.name, {} if f.name == "selected_options" else None)
