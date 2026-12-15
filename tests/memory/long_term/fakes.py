"""Test helpers shared by the long-term memory tests."""

import string


def letter_vector(text):
    """A fake embedding: how often each letter a-z appears, plus 1, so no vector is all zeros."""
    lowered = text.casefold()
    return [1.0, *(float(lowered.count(letter)) for letter in string.ascii_lowercase)]


class Embedder:
    """A fake embedding function that records every call; ``vectors`` overrides some texts."""

    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [self.vectors.get(text) or letter_vector(text) for text in texts]
