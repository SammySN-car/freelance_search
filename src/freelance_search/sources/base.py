from typing import Protocol

import httpx

from ..models import Listing


class JobSource(Protocol):
    name: str

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        """Fetch and normalize listings from this source."""


def source_id(source: str, value: str) -> str:
    return f"{source}:{value}"
