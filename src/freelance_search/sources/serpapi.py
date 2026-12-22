import httpx

from ..models import Listing
from .base import optional_text, source_id, text

SERPAPI_URL = "https://serpapi.com/search.json"


class SerpApiSource:
    name = "serpapi"

    def __init__(self, api_key: str, queries: list[str], location: str = "") -> None:
        self.api_key = api_key
        self.queries = queries
        self.location = location.strip()

    async def fetch(self, client: httpx.AsyncClient) -> list[Listing]:
        listings: list[Listing] = []
        for query in self.queries:
            params = {"engine": "google_jobs", "q": query, "api_key": self.api_key}
            if self.location:
                params["location"] = self.location
            response = await client.get(SERPAPI_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            for job in payload.get("jobs_results") or []:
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
