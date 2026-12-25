"""离线检查客户端逐段选档和历史反馈。"""

from decimal import Decimal
from pathlib import Path
from random import Random

import pytest

from src.client.client import Client
from src.client.data_adjustment import HistoryBasedStrategy
from src.client.training.runner import ALLOWED_ROUND_SIZES


def make_client(cid="A"):
    return Client(cid, {}, Path(), Path(), Path(), Path(), Path(), {})


def test_random_start_and_one_choice_per_segment_per_client():
    strategy = HistoryBasedStrategy(rng=Random(42))
    sizes = tuple(sorted(ALLOWED_ROUND_SIZES))
    expected = Random(42)
    a, b = make_client(), make_client("B")
    for client in (a, b):
        first = expected.choice(sizes)
        for _ in range(5):
            assert strategy.choose_data_size(client, 1) == first
        assert client.initial_size == client.data_size == first
        assert client.settlements == []

    strategy.record_result(a, 1, won=False)
    assert a.settlements == [
        {
            "segment_id": 1,
            "data_size": a.initial_size,
            "won": False,
            "net_profit": Decimal(0),
        }
    ]
    assert not b.settlements
    strategy.record_result(b, 1, won=True, net_profit=Decimal("2.75"))
    assert b.settlements[0]["net_profit"] == Decimal("2.75")
    assert strategy.choose_data_size(a, 2) == 25
    assert strategy.choose_data_size(b, 2) == 10
    assert (a.initial_size, b.initial_size) == (30, 5)


def test_no_wins_explore_one_level_then_smallest_untried_then_hold():
    strategy = HistoryBasedStrategy([30, 5, 15, 10], rng=Random(5))
    client = make_client()
    for segment, expected in enumerate([15, 10, 5, 30, 30], start=1):
        assert strategy.choose_data_size(client, segment) == expected
        strategy.record_result(client, segment, won=False)


def test_adjacent_level_when_sizes_are_uneven_and_segment_id_is_already_set():
    strategy = HistoryBasedStrategy([5, 15, 30], rng=Random(0))
    client = make_client()
    client.segment_id = 1
    assert strategy.choose_data_size(client, 1) == 15
    strategy.record_result(client, 1, won=True, net_profit=Decimal("0.50"))
    assert strategy.choose_data_size(client, 2) == 30


def test_document_example_losses_count_in_mean_profit():
    # 每轮 8 题的三段收益为 6、0、3，平均为 3，低于每轮 6 题的 4。
    strategy = HistoryBasedStrategy([6, 8, 10])
    client = make_client()
    client.settlements = history([(6, 4), (8, 6), (8, None), (8, 3)])
    assert strategy.choose_data_size(client, 5) == 6


def history(rows):
    """每行是每轮题量和整段收益，None 表示落标。"""
    return [
        {
            "segment_id": segment,
            "data_size": size,
            "won": profit is not None,
            "net_profit": Decimal(profit or 0),
        }
        for segment, (size, profit) in enumerate(rows, start=1)
    ]


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([(10, 0)], 15),  # 中标净收益为零也属于中标
        ([(30, 4)], 25),
        ([(15, 3), (10, 4)], 5),  # 上档已试，改试下档
        ([(5, 2), (15, 3), (10, 4)], 10),  # 两侧都已试，不能跳档
        ([(5, 2), (15, 2)], 20),  # 并列最高时仍探索
        ([(15, 3), (5, 3), (10, 2)], 5),  # 回到收益最高档，完全并列取较小档
        ([(5, 2), (10, 10), (10, None)], 5),  # 落标优先看中标率
        ([(5, 2), (10, 3), (15, None)], 10),  # 中标率相同再看收益
        ([(10, 2), (5, 2), (15, None)], 5),
        ([(15, None), (20, None)], 5),  # 从未中标且下档已试
    ],
)
def test_decisions_from_settled_history(rows, expected):
    client = make_client()
    client.settlements = history(rows)
    assert HistoryBasedStrategy().choose_data_size(client, len(rows) + 1) == expected


def test_only_one_result_for_the_selected_segment():
    strategy = HistoryBasedStrategy([10])
    client = make_client()
    with pytest.raises(ValueError, match="段号"):
        strategy.choose_data_size(client, 0)
    assert strategy.choose_data_size(client, 1) == 10
    with pytest.raises(ValueError, match="尚未"):
        strategy.choose_data_size(client, 2)
    with pytest.raises(ValueError, match="段号"):
        strategy.record_result(client, 2, won=False)
    assert not client.settlements
    strategy.record_result(client, 1, won=True, net_profit=Decimal("1"))
    with pytest.raises(ValueError, match="已记录"):
        strategy.record_result(client, 1, won=False)
    with pytest.raises(ValueError, match="已结算"):
        strategy.choose_data_size(client, 1)
    assert len(client.settlements) == 1
    assert strategy.choose_data_size(client, 2) == 10


@pytest.mark.parametrize("sizes", [[], [0], [-5, 10], [True], [5.0], [5, 5]])
def test_invalid_levels(sizes):
    with pytest.raises(ValueError, match="档位"):
        HistoryBasedStrategy(sizes)


@pytest.mark.parametrize(
    "won,profit",
    [(1, Decimal(1)), (True, None), (True, Decimal("NaN")), (False, Decimal(1))],
)
def test_invalid_result_leaves_history_unchanged(won, profit):
    strategy = HistoryBasedStrategy()
    client = make_client()
    strategy.choose_data_size(client, 1)
    with pytest.raises(ValueError):
        strategy.record_result(client, 1, won=won, net_profit=profit)
    assert not client.settlements
