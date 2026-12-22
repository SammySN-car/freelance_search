import logging

import httpx

from ..models import Listing
from .base import optional_text, source_id, text

SERPAPI_URL = "https://serpapi.com/search.json"
LOGGER = logging.getLogger(__name__)


class SerpApiSource:
    name = "serpapi"

    def __init__(self, api_key: str, queries: list[str], location: str = "") -> None:
        self.api_key = api_key
        self.queries = queries
        self.location = location.strip()

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        """Run every query; one failed query (e.g. a 429) keeps the others' results.

        Each query costs a SerpApi credit, so results already paid for are not thrown
        away. The source fails only when every query failed.
        """
        listings: list[Listing] = []
        failures: list[str] = []
        for query in self.queries:
            try:
                listings.extend(await self._fetch_query(client, query))
            except (httpx.HTTPError, ValueError, AttributeError, TypeError) as exc:
                failures.append(f"{query!r}: {self._redact(exc)}")
                LOGGER.warning("SerpApi query %r failed: %s", query, failures[-1])
        if failures and len(failures) == len(self.queries):
            # A fresh exception, not chained: httpx errors carry the URL with the API key.
            raise RuntimeError("all SerpApi queries failed; " + "; ".join(failures)) from None
        return listings

    def _redact(self, exc: Exception) -> str:
        message = f"{type(exc).__name__}: {exc}"
        return message.replace(self.api_key, "***") if self.api_key else message

    async def _fetch_query(self, client: httpx.AsyncClient, query: str) -> list[Listing]:
        params = {"engine": "google_jobs", "q": query, "api_key": self.api_key}
        if self.location:
            params["location"] = self.location
        response = await client.get(SERPAPI_URL, params=params)
        response.raise_for_status()
        listings: list[Listing] = []
        for job in response.json().get("jobs_results") or []:
            if not isinstance(job, dict):
                continue
            # source_link is the origin posting and stays valid;
            # share_link is Google's session URL (htidocid) and rots in days
            url = text(job.get("source_link")) or text(job.get("share_link"))
            if not url:
                continue
            job_id = job.get("job_id") or url
            listings.append(
                Listing(
                    listing_id=source_id(self.name, str(job_id)),
                    title=text(job.get("title"), "Untitled job"),
                    company=text(job.get("company_name"), "Unknown company"),
                    url=url,
                    source=self.name,
                    description=text(job.get("description")),
                    pay=optional_text((job.get("detected_extensions") or {}).get("salary")),
                    location=optional_text(job.get("location")),
                )
            )
        return listings
