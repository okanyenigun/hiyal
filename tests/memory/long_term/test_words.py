"""Words ranks memories by BM25, whose two settings the app can change."""

import pytest

from hiyal.memory.long_term import MemoryItem, Words


def items(*contents):
    return [MemoryItem(content=content, owner_id="u", kind="semantic") for content in contents]


def ranked(words, query, *contents):
    return [item.content for item in words.rank(query, items(*contents))]


def test_the_usual_settings_by_default():
    words = Words()
    assert (words.k1, words.b) == (1.5, 0.75)


def test_k1_decides_whether_repeating_a_word_adds():
    assert ranked(Words(), "trains", "trains", "trains trains trains") == ["trains trains trains", "trains"]
    assert ranked(Words(k1=0), "trains", "trains", "trains trains trains") == ["trains", "trains trains trains"]  # a tie


def test_b_decides_how_much_a_long_memory_is_discounted():
    long, short = "trains buses cars planes boats", "trains"
    assert ranked(Words(), "trains", long, short) == [short, long]
    assert ranked(Words(b=0), "trains", long, short) == [long, short]  # a tie


@pytest.mark.parametrize("settings", [{"k1": -1}, {"k1": "1.5"}, {"k1": True}, {"b": 1.5}, {"b": -0.1}, {"b": None}])
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        Words(**settings)
