"""Shared exception types for Wedora's wedding-planning tools."""

from __future__ import annotations


class ToolInputError(ValueError):
    """Raised when a tool receives invalid input."""


class ToolExecutionError(RuntimeError):
    """Raised when a tool fails while executing (e.g. an external provider failure)."""
