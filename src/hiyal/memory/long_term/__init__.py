"""Long-term memory: what an application remembers about an owner across sessions.

The app talks to a ``LongTermMemoryManager``, which calls the parts below in order.

Writing: an extractor turns content into memory items; a reconciler fits them
with the stored ones (adding, confirming, ending), and a storage keeps them.
Reading: a search finds candidates in the storage, fast and rough; selectors
judge which of them help with the request, and a presenter writes them as
text for the model.
"""

from ...utility import Embed
from .extractors import BaseExtractor, Content, LLMExtractor
from .manager import LongTermMemoryManager
from .presenter import Presenter
from .profile import (
    BaseProfileStorage,
    FileProfileStorage,
    InMemoryProfileStorage,
    Profiler,
    ProfileVersion,
    SQLiteProfileStorage,
)
from .reconciler import Consolidator, Plan, Reconciler
from .schemas import EndReason, ExtractedMemories, Memory, MemoryItem, MemoryKind, MemoryOrigin
from .search import BaseSource, CandidateSearch, MeaningSearch, RecentSearch, WordSearch
from .selectors import BaseSelector, LLMRanker, LLMSelector
from .storage import (
    BaseStorage,
    BaseVectorStorage,
    FileStorage,
    InMemoryStorage,
    PinnedFilter,
    QdrantStorage,
    SQLiteStorage,
    SQLiteVectorStorage,
)
from .words import Words

__all__ = [
    "BaseExtractor",
    "BaseProfileStorage",
    "BaseSelector",
    "BaseSource",
    "BaseStorage",
    "BaseVectorStorage",
    "CandidateSearch",
    "Consolidator",
    "Content",
    "Embed",
    "EndReason",
    "ExtractedMemories",
    "FileProfileStorage",
    "FileStorage",
    "InMemoryProfileStorage",
    "InMemoryStorage",
    "LLMExtractor",
    "LLMRanker",
    "LLMSelector",
    "LongTermMemoryManager",
    "MeaningSearch",
    "Memory",
    "MemoryItem",
    "MemoryKind",
    "MemoryOrigin",
    "PinnedFilter",
    "Plan",
    "Presenter",
    "ProfileVersion",
    "Profiler",
    "Reconciler",
    "QdrantStorage",
    "RecentSearch",
    "SQLiteProfileStorage",
    "SQLiteStorage",
    "SQLiteVectorStorage",
    "WordSearch",
    "Words",
]
