"""每个训练段开始时，服务器通过统一接口招募客户端。"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal


class InsufficientBudgetError(ValueError):
    """本段补贴超过剩余预算，服务器应结束招募。"""

    def __init__(self, required: Decimal):
        super().__init__("补贴总额超过本段预算")
        self.required = required


@dataclass(frozen=True)
class RecruitedClient:
    """一名中选客户端的原始报价和服务器应付的补贴。"""

    client_id: str
    bid: Decimal
    payment: Decimal


def _check_amount(amount: Decimal, name: str) -> None:
    if not isinstance(amount, Decimal) or not amount.is_finite() or amount < 0:
        raise ValueError(f"{name}必须是非负、有限的 Decimal 金额")


class RecruitmentStrategy(ABC):
    """服务器为本段设置招募人数 k 和预算 budget，具体算法实现 _select_and_pay。"""

    def __init__(self, k: int, budget: Decimal) -> None:
        if type(k) is not int or k < 1:
            raise ValueError("招募人数 k 必须是正整数")
        _check_amount(budget, "本段预算")
        self.k = k
        self.budget = budget

    def recruit(
        self,
        bids: Mapping[str, Decimal],
        data_sizes: Mapping[str, int],
    ) -> list[RecruitedClient]:
        """按客户端 ID 对齐报价和本段总数据量，返回恰好 k 名中选客户端。"""
        if bids.keys() != data_sizes.keys():
            raise ValueError("报价和本段数据量的客户端 ID 不一致")
        if len(bids) < self.k:
            raise ValueError("参与报价的客户端不足 k 个")
        for cid, bid in bids.items():
            _check_amount(bid, f"{cid} 的报价")
            if type(data_sizes[cid]) is not int or data_sizes[cid] < 1:
                raise ValueError(f"{cid} 的本段数据量必须是正整数")

        payments = self._select_and_pay(bids, data_sizes)
        if len(payments) != self.k or not payments.keys() <= bids.keys():
            raise ValueError("必须从参与报价的客户端中选出恰好 k 个不同的客户端")
        for cid, payment in payments.items():
            _check_amount(payment, f"{cid} 的补贴")
        required = sum(payments.values(), Decimal("0"))
        if required > self.budget:
            raise InsufficientBudgetError(required)
        return [
            RecruitedClient(cid, bids[cid], payment)
            for cid, payment in payments.items()
        ]

    @abstractmethod
    def _select_and_pay(
        self,
        bids: Mapping[str, Decimal],
        data_sizes: Mapping[str, int],
    ) -> Mapping[str, Decimal]:
        """由具体算法选人并计算补贴，返回中选客户端 ID 到补贴金额的映射。"""
        ...
