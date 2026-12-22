import httpx

from ..models import Listing
from .base import optional_text, source_id, text

ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"


class ArbeitnowSource:
    name = "arbeitnow"

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        response = await client.get(ARBEITNOW_URL)
        response.raise_for_status()
        listings = []
        for job in response.json().get("data") or []:
            if not isinstance(job, dict):
                continue
            url = text(job.get("url"))
            if not url:
                continue
            job_id = job.get("slug") or url
            listings.append(
                Listing(
                    listing_id=source_id(self.name, str(job_id)),
                    title=text(job.get("title"), "Untitled job"),
                    company=text(job.get("company_name"), "Unknown company"),
                    url=url,
                    source=self.name,
                    description=text(job.get("description")),
                    location=optional_text(job.get("location")),
                )
            )
        return listings
