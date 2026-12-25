"""用联邦 Skill 的质量分数执行 RABORN 选标和支付（公式 5、7）。"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from typing import TYPE_CHECKING

from src.common.parameters import ROUND_SIZES

from .base import RecruitmentStrategy

if TYPE_CHECKING:
    from src.server.server import ClientRecord


class RABORNStrategy(RecruitmentStrategy):
    """一次招募覆盖整个训练段。budget 传入段首剩余总预算。"""

    def __init__(
        self,
        k: int,
        budget: Decimal,
        clients: Mapping[str, ClientRecord],
        *,
        rounds_per_segment: int = 5,
        alpha: float = 0.2,
    ) -> None:
        super().__init__(k, budget)
        if type(rounds_per_segment) is not int or rounds_per_segment < 1:
            raise ValueError("每段轮数必须是正整数")
        if type(alpha) not in (float, int) or not 0 <= alpha <= 1:
            raise ValueError("执行能力权重 alpha 必须在 0 到 1 之间")
        self.clients = clients
        self.rounds_per_segment = rounds_per_segment
        self.alpha = Fraction(str(alpha))
        self.qualities: dict[str, float] = {}

    def _quality(self, cid: str, total_size: int) -> Fraction:
        per_round, remainder = divmod(total_size, self.rounds_per_segment)
        if remainder:
            raise ValueError(f"{cid} 的本段总题量必须能被每段轮数整除")
        if per_round not in ROUND_SIZES:
            raise ValueError(f"{cid} 的每轮题量必须是 {ROUND_SIZES} 之一")
        client = self.clients.get(cid)
        if client is None or client.client_id != cid:
            raise ValueError(f"{cid} 未登记或登记的客户端 ID 不一致")
        for name in ("exec_score", "reflect_score"):
            score = getattr(client, name)
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError(f"{cid} 的 {name} 必须是 0 到 1 之间的数值")

        execution = Fraction(str(client.exec_score))
        reflection = Fraction(str(client.reflect_score))
        ability = self.alpha * execution + (1 - self.alpha) * reflection
        # 《客户端评估方法的合理性分析》：收益曲线的自变量是每轮题量 d。
        exponent = (Decimal(per_round) / 20) ** 4
        gain = Decimal(1) - (-exponent).exp()
        return self.rounds_per_segment * ability * Fraction(gain)

    def _select_and_pay(
        self,
        bids: Mapping[str, Decimal],
        data_sizes: Mapping[str, int],
    ) -> dict[str, Decimal]:
        if len(bids) <= self.k:
            raise ValueError("RABORN 排除一名中标者后仍需至少 k 人，报价人数须大于 k")
        if any(bid == 0 for bid in bids.values()):
            raise ValueError("RABORN 报价必须大于 0")

        ids = sorted(bids)
        prices = {cid: Fraction(bids[cid]) for cid in ids}
        qualities = {cid: self._quality(cid, data_sizes[cid]) for cid in ids}

        # 式（5）。每组只计算一次。组合按 ID 字典序生成，并列时保留第一组。
        ratios = {
            group: sum(qualities[i] for i in group) / sum(prices[i] for i in group)
            for group in combinations(ids, self.k)
        }
        winners = max(ratios, key=ratios.__getitem__)
        total_quality = sum(qualities[i] for i in winners)
        total_bid = sum(prices[i] for i in winners)
        payments = {}
        for cid in winners:
            # 式（7）。用不含该端的最佳组合做比较，原中标组其余报价不变。
            alternative = max(r for group, r in ratios.items() if cid not in group)
            if alternative == 0:
                raise ValueError(f"排除 {cid} 后最高组合质量为零，无法计算补贴")
            payment = total_quality / alternative - (total_bid - prices[cid])
            # 组合比较和支付运算保留分数精度，只在输出金额时转回 Decimal。
            payments[cid] = Decimal(payment.numerator) / Decimal(payment.denominator)

        self.qualities = {cid: float(q) for cid, q in qualities.items()}
        return payments
