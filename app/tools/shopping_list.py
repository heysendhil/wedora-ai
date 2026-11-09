"""Tool: create_shopping_list."""

from __future__ import annotations

from dataclasses import dataclass

from app.tools.errors import ToolInputError


@dataclass(frozen=True)
class ShoppingListItemInput:
    event: str
    item: str
    quantity: int


@dataclass(frozen=True)
class ShoppingListItem:
    event: str
    item: str
    quantity: int


@dataclass(frozen=True)
class ShoppingList:
    items: list[ShoppingListItem]
    items_by_event: dict[str, list[ShoppingListItem]]
    total_quantity_by_item: dict[str, int]


def create_shopping_list(items: list[ShoppingListItemInput]) -> ShoppingList:
    """Build a structured shopping list, grouped by event and totalled by item."""
    if not items:
        raise ToolInputError("items must not be empty")

    result_items: list[ShoppingListItem] = []
    items_by_event: dict[str, list[ShoppingListItem]] = {}
    total_quantity_by_item: dict[str, int] = {}

    for entry in items:
        if not entry.event.strip():
            raise ToolInputError("event must not be empty")
        if not entry.item.strip():
            raise ToolInputError("item must not be empty")
        if entry.quantity <= 0:
            raise ToolInputError(f"quantity for '{entry.item}' must be a positive integer")

        shopping_item = ShoppingListItem(event=entry.event, item=entry.item, quantity=entry.quantity)
        result_items.append(shopping_item)
        items_by_event.setdefault(entry.event, []).append(shopping_item)
        total_quantity_by_item[entry.item] = total_quantity_by_item.get(entry.item, 0) + entry.quantity

    return ShoppingList(
        items=result_items,
        items_by_event=items_by_event,
        total_quantity_by_item=total_quantity_by_item,
    )
