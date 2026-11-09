"""Result of running one EvalCase."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EvalStatus = Literal["passed", "failed", "skipped"]


@dataclass(frozen=True)
class EvalResult:
    case_id: str
    category: str
    subcategory: str
    status: EvalStatus
    reason: str = ""
