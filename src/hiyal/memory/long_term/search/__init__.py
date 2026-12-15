"""Candidate search: finding a few dozen candidates in a large storage, for the selectors."""

from .candidates import CandidateSearch
from .sources import BaseSource, MeaningSearch, RecentSearch, WordSearch

__all__ = ["BaseSource", "CandidateSearch", "MeaningSearch", "RecentSearch", "WordSearch"]
