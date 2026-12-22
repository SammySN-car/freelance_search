import httpx

from ..models import Listing
from .base import optional_text, source_id, text

JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs"


class JobicySource:
    name = "jobicy"

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        response = await client.get(JOBICY_URL)
        response.raise_for_status()
        payload = response.json()
        listings = []
        for job in payload.get("jobs") or []:
            if not isinstance(job, dict):
                continue
            url = text(job.get("url")) or text(job.get("jobUrl"))
            if not url:
                continue
            job_id = job.get("id") or url
            listings.append(
                Listing(
                    listing_id=source_id(self.name, str(job_id)),
                    title=text(job.get("jobTitle"), "Untitled job"),
                    company=text(job.get("companyName"), "Unknown company"),
                    url=url,
                    source=self.name,
                    description=text(job.get("jobDescription")),
                    pay=optional_text(job.get("salary")),
                    location=optional_text(job.get("jobGeo")),
                )
            )
        return listings
