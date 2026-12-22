from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Listing:
    listing_id: str
    title: str
    company: str
    url: str
    source: str
    description: str = ""
    pay: str | None = None
    location: str | None = None
    published_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ScoreResult:
    score: float
    reason: str


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    embeddings: dict[str, list[float]]
    errors: dict[str, str]


@dataclass(frozen=True, slots=True)
class ScoreBatchResult:
    scores: dict[str, ScoreResult]
    errors: dict[str, str]


@dataclass(frozen=True, slots=True)
class OllamaHealth:
    reachable: bool
    model_present: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class GithubVerdict:
    level: str
    summary: str
    repos_total: int
    repos_read: int
    analyzed_at: str
