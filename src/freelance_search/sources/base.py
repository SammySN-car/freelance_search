from typing import Protocol

import httpx

from ..models import Listing


class JobSource(Protocol):
    name: str

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        """Fetch and normalize listings from this source."""


def source_id(source: str, value: str) -> str:
    return f"{source}:{value}"


def text(value: object, default: str = "") -> str:
    """Return a stripped string field, or default when the feed sends null/blank."""
    if value is None:
        return default
    cleaned = str(value).strip()
    return cleaned or default


def optional_text(value: object) -> str | None:
    """Like text(), but None for missing, blank or zero values (e.g. salary 0)."""
    return text(value) or None if value else None
