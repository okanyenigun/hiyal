"""A selector chain judges candidates step by step, and never drops a pinned one."""

import asyncio

import pytest

from hiyal.memory.long_term import BaseSelector, MemoryItem


def item(content, **fields):
    return MemoryItem(content=content, kind="semantic", owner_id="a", **fields)


def contents(items):
    return [picked.content for picked in items]


class Without(BaseSelector):
    """Drops the items holding a word, and records what it was given."""

    def __init__(self, word):
        self.word = word
        self.seen = []

    def _pick(self, query, items):
        self.seen.append((query, contents(items)))
        return [i for i in items if self.word not in i.content]


class Reversed(BaseSelector):
    def _pick(self, query, items):
        return items[::-1]


def test_each_step_picks_from_what_the_previous_one_kept():
    last = Without("b")
    chain = Without("a").then(last)
    assert contents(chain.select("q", [item("a1"), item("b1"), item("c1")])) == ["c1"]
    assert last.seen == [("q", ["b1", "c1"])]


def test_a_step_may_reorder():
    assert contents(Reversed().select("q", [item("1"), item("2")])) == ["2", "1"]


def test_pinned_memories_skip_the_steps_and_lead():
    step = Without("nuts")
    picked = step.select("q", [item("likes trains"), item("allergic to nuts", pinned=True)])
    assert contents(picked) == ["allergic to nuts", "likes trains"]
    assert step.seen == [("q", ["likes trains"])]


@pytest.mark.parametrize("answer", [lambda items: [item("invented")], lambda items: items + items])
def test_a_step_only_picks(answer):
    class Bad(BaseSelector):
        def _pick(self, query, items):
            return answer(items)

    with pytest.raises(ValueError, match="only picks"):
        Bad().select("q", [item("1")])


@pytest.mark.parametrize("query", [3, None, ["Plan a trip."]])
def test_the_query_is_a_plain_text(query):
    with pytest.raises(TypeError, match="query must be a str"):
        Reversed().select(query, [])


def test_a_chain_refuses_a_loop_and_a_stranger():
    first = Reversed()
    with pytest.raises(ValueError, match="only once"):
        first.then(first)
    with pytest.raises(TypeError, match="links selectors"):
        first.then("step")


def test_the_async_twin_does_the_same():
    chain = Reversed().then(Without("old"))
    items = [item("pin", pinned=True), item("old"), item("1"), item("2")]
    assert contents(asyncio.run(chain.select_async("q", items))) == ["pin", "2", "1"]
