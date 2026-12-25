"""段首用本端选定的每轮题量和段首 Skill 长度估算成本，生成整段报价。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from src.client.client import Client

from .pricing import ModelPricing, TokenPrices


@dataclass(frozen=True)
class SegmentBid:
    """招募时按 client_id 提交 bid 和 total_data_size，其余信息留在本端。"""

    client_id: str
    bid: Decimal
    total_data_size: int
    estimated_cost: Decimal
    prices: TokenPrices


class BiddingStrategy(ABC):
    def __init__(self, pricing: ModelPricing | None = None) -> None:
        self.pricing = pricing if pricing is not None else ModelPricing()

    def question_cost(
        self,
        client: Client,
        *,
        skill_length: int,
        extra_input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        at: datetime | None = None,
        is_holiday: bool = False,
    ) -> tuple[Decimal, TokenPrices]:
        """用单题总输入选价，再将命中缓存的部分单独计费。

        取段首 Skill 长度加上其余输入作为 X+C。输入、输出含按题分摊的反思用量。
        """
        if any(type(n) is not int or n < 0 for n in (skill_length, extra_input_tokens)):
            raise ValueError("Skill 长度和每题额外输入 Token 数必须是非负整数")

        input_tokens = skill_length + extra_input_tokens
        prices = self.pricing.lookup(
            client.client_model.get("base_url"),
            client.client_model.get("model"),
            input_tokens,
            at=at,
            is_holiday=is_holiday,
        )
        return prices.cost(input_tokens, output_tokens, cached_input_tokens), prices

    def quote(
        self,
        client: Client,
        *,
        skill_length: int,
        extra_input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        rounds_per_segment: int = 5,
        at: datetime | None = None,
        is_holiday: bool = False,
    ) -> SegmentBid:
        """按整段题数 H·d 乘以单题未命中输入、命中输入与输出的合计费用。"""
        size = client.data_size
        if type(size) is not int or size <= 0:
            raise ValueError("请先选定本段的每轮题量")
        if type(rounds_per_segment) is not int or rounds_per_segment <= 0:
            raise ValueError("每段轮数必须是正整数")
        question_cost, prices = self.question_cost(
            client,
            skill_length=skill_length,
            extra_input_tokens=extra_input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            at=at,
            is_holiday=is_holiday,
        )
        total = rounds_per_segment * size
        estimated_cost = total * question_cost
        bid = self._bid(estimated_cost)
        if not isinstance(bid, Decimal) or not bid.is_finite() or bid <= 0:
            raise ValueError(f"{client.client_id} 的 RABORN 报价必须是大于零的有限金额")
        return SegmentBid(
            client_id=client.client_id,
            bid=bid,
            total_data_size=total,
            estimated_cost=estimated_cost,
            prices=prices,
        )

    @abstractmethod
    def _bid(self, estimated_cost: Decimal) -> Decimal:
        """根据预计整段成本确定实际报价。"""
        ...


class CostBasedStrategy(BiddingStrategy):
    """按本段预计成本如实报价。"""

    def _bid(self, estimated_cost: Decimal) -> Decimal:
        return estimated_cost
