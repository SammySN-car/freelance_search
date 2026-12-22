import httpx

from ..models import Listing
from .base import optional_text, source_id, text

REMOTEOK_URL = "https://remoteok.com/api"


class RemoteOKSource:
    name = "remoteok"

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        response = await client.get(REMOTEOK_URL)
        response.raise_for_status()
        listings = []
        for job in response.json():
            url = text(job.get("url")) if isinstance(job, dict) else ""
            if not url:
                continue
            job_id = job.get("id") or url
            listings.append(
                Listing(
                    listing_id=source_id(self.name, str(job_id)),
                    title=text(job.get("position"), "Untitled job"),
                    company=text(job.get("company"), "Unknown company"),
                    url=url,
                    source=self.name,
                    description=text(job.get("description")),
                    pay=optional_text(job.get("salary")),
                    location=optional_text(job.get("location")),
                )
            )
        return listings
