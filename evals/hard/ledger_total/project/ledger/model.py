from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Entry:
    id: str
    when: datetime
    cents: int
    category: str
