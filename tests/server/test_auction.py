"""离线验证 RABORN 的整组选标、逐人支付和段首预算检查。"""

from decimal import Decimal
from math import exp
from pathlib import Path

import pytest

from src.server.aggregation import ServerAggregator
from src.server.auction import InsufficientBudgetError, RABORNStrategy, RecruitedClient
from src.server.server import ClientRecord, PatchSubmission, Server


def records(scores):
    return {
        cid: ClientRecord(cid, {}, exec_score=score, reflect_score=score)
        for cid, score in scores.items()
    }


def test_group_ratio_and_excluding_one_winner():
    # 同题量时质量比为 6:4:3:1。个人排名前二为 A、B，最佳组合却是 A、D。
    clients = records({"A": 0.6, "B": 0.4, "C": 0.3, "D": 0.1})
    bids = dict(zip("ABCD", map(Decimal, [1, 2, 2, 1])))
    auction = RABORNStrategy(2, Decimal("4.10"), clients)
    selected = auction.recruit(bids, dict.fromkeys("DCBA", 25))
    # 去掉 A 后最优组为 BC，去掉 D 后为 AB。补贴分别为 7/(7/4)-1 和 7/(10/3)-1。
    assert selected == [
        RecruitedClient("A", Decimal(1), Decimal(3)),
        RecruitedClient("D", Decimal(1), Decimal("1.10")),
    ]
    with pytest.raises(InsufficientBudgetError):
        RABORNStrategy(2, Decimal("4.09"), clients).recruit(
            bids, dict.fromkeys(bids, 25)
        )


def test_segment_quantity_and_ability_weights():
    clients = {
        "A": ClientRecord("A", {}, exec_score=1, reflect_score=0.125),
        "B": ClientRecord("B", {}, exec_score=0, reflect_score=0.5),
    }
    bids = dict.fromkeys(clients, Decimal("2.5"))
    auction = RABORNStrategy(1, Decimal(200), clients)
    assert auction.recruit(bids, {"A": 25, "B": 25})[0].client_id == "B"
    result = auction.recruit(bids, {"B": 25, "A": 75})
    assert result[0].client_id == "A"
    gain_a = 1 - exp(-((15 / 20) ** 4))
    gain_b = 1 - exp(-((5 / 20) ** 4))
    assert auction.qualities["A"] == pytest.approx(5 * 0.3 * gain_a)
    assert auction.qualities["B"] == pytest.approx(5 * 0.4 * gain_b)
    assert float(result[0].payment) == pytest.approx(
        2.5 * 0.3 * gain_a / (0.4 * gain_b)
    )


@pytest.mark.parametrize("rounds", [3, 5])
@pytest.mark.parametrize("alpha", [0, 0.5, 1])
def test_quality_curve_uses_per_round_size_and_segment_multiplier(rounds, alpha):
    clients = {"A": ClientRecord("A", {}, 0.7, 0.3)}
    auction = RABORNStrategy(
        1, Decimal(20), clients, rounds_per_segment=rounds, alpha=alpha
    )
    ability = alpha * 0.7 + (1 - alpha) * 0.3
    for d in (5, 10, 15, 20, 25, 30):
        q = float(auction._quality("A", rounds * d))
        assert q == pytest.approx(rounds * ability * (1 - exp(-((d / 20) ** 4))))


def test_tie_breaks_by_id_regardless_of_submission_order():
    clients = records(dict.fromkeys("ABC", 0.5))
    auction = RABORNStrategy(2, Decimal(2), clients, rounds_per_segment=2)
    for order in ("ACB", "BCA", "CBA"):
        result = auction.recruit(
            dict.fromkeys(order, Decimal(1)), dict.fromkeys(order, 10)
        )
        assert [c.client_id for c in result] == ["A", "B"]
        assert all(c.payment == c.bid for c in result)


def make_server(balance):
    clients = records(dict.fromkeys("ABCDEFGHIJ", 0.1))
    clients["D"] = ClientRecord("D", {}, 0.4, 0.4)
    return Server(
        server_model={},
        server_prompt=Path("aggregate.md"),
        rewrite_prompt=Path("rewrite.md"),
        Server_history_skills=Path("skills"),
        clients=clients,
        skill_token_count=100,
        total_budget=Decimal(100),
        remaining_budget=Decimal(balance),
    )


@pytest.mark.parametrize(
    "a_bid,expected", [(1, {"A": 4, "B": 4, "C": 4}), (3, {"A": 4, "B": 3, "C": 3})]
)
def test_ten_choose_three_with_exact_balance_and_no_early_charge(a_bid, expected):
    server = make_server(sum(expected.values()))
    bids = dict.fromkeys(server.clients, Decimal(10))
    bids.update(A=Decimal(a_bid), B=Decimal(1), C=Decimal(1))
    result = server.recruit_segment(1, bids, dict.fromkeys(bids, 25))
    segment = server.current_segment
    assert not server.is_final
    assert [c.client_id for c in result] == segment.winners == ["A", "B", "C"]
    assert segment.payments == expected
    assert segment.total_payment == server.remaining_budget == sum(expected.values())
    gain = 1 - exp(-((5 / 20) ** 4))
    assert segment.total_quality == pytest.approx(3 * 5 * 0.1 * gain)
    assert len(segment.bids) == 10
    assert segment.bids["A"].bid == Decimal(a_bid)
    assert segment.bids["D"].quality == pytest.approx(5 * 0.4 * gain)
    assert segment.bids["D"].data_size == 5
    assert segment.bids["D"].skill_length == 100
    assert server.cumulative_quality == 0 and not server.segment_history


def test_over_budget_stops_without_recording_a_segment():
    server = make_server(11)
    bids = dict.fromkeys(server.clients, Decimal(10))
    bids.update(A=Decimal(1), B=Decimal(1), C=Decimal(1))
    assert server.recruit_segment(1, bids, dict.fromkeys(bids, 25)) is None
    assert server.is_final and server.current_segment is None
    assert server.remaining_budget == 11
    assert server.cumulative_quality == 0 and not server.segment_history


def test_aggregator_uses_recruited_clients_for_five_rounds(tmp_path):
    server = make_server(20)
    server.Server_history_skills = tmp_path / "skills"
    bids = dict.fromkeys(server.clients, Decimal(10))
    bids.update(A=Decimal(1), B=Decimal(1), C=Decimal(1))
    sizes = dict.fromkeys(bids, 25)
    server.recruit_segment(1, bids, sizes)
    with pytest.raises(ValueError, match="不能覆盖"):
        server.recruit_segment(1, bids, sizes)

    # 空补丁走真实聚合收包路径，无须调用模型；名单只从 current_segment 读取。
    aggregator = ServerAggregator(server, None, len, merged_dir=tmp_path / "merged")
    for round_id in range(1, 6):
        packets = [
            PatchSubmission(cid, round_id, "", order)
            for order, cid in enumerate("ABCD", 1)
        ]
        result = aggregator.aggregate(round_id, "", packets)
        assert result.success, result.error
        assert result.skipped == ["D 未参训"]
        assert [p.client_id for p in server.current_round.received_patches] == list(
            "ABC"
        )
        assert server.current_round.is_segment_end == (round_id == 5)
    assert server.remaining_budget == 20


def test_invalid_bids_cannot_be_treated_as_budget_exhaustion():
    server = make_server(1)
    bids = dict.fromkeys(server.clients, Decimal(1))
    sizes = dict.fromkeys(bids, 25)
    with pytest.raises(ValueError, match="大于 k"):
        server.recruit_segment(1, bids, sizes, k=10)
    with pytest.raises(ValueError, match="大于 0"):
        server.recruit_segment(1, {**bids, "A": Decimal(0)}, sizes)
    with pytest.raises(ValueError, match="整除"):
        server.recruit_segment(1, bids, {**sizes, "A": 26})
    server.clients["B"].exec_score = None
    with pytest.raises(ValueError, match="B 的 exec_score"):
        server.recruit_segment(1, bids, sizes)
    assert not server.is_final and server.current_segment is None


def test_no_positive_alternative_has_no_defined_payment():
    auction = RABORNStrategy(1, Decimal(10), records({"A": 1, "B": 0}))
    with pytest.raises(ValueError, match="最高组合质量为零"):
        auction.recruit(dict.fromkeys("AB", Decimal(1)), dict.fromkeys("AB", 25))
