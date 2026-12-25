"""各题量策略共用的段首选档和段末反馈接口。"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from decimal import Decimal
from random import Random
from typing import Any

from src.client.client import Client
from src.common.parameters import ROUND_SIZES


class DataAdjustmentStrategy(ABC):
    """每个客户端独立保存历史。档位按每轮题量从小到大排列。"""

    def __init__(
        self,
        sizes: Sequence[int] = ROUND_SIZES,
        *,
        rng: Random | None = None,
    ) -> None:
        if not sizes or any(type(d) is not int or d <= 0 for d in sizes):
            raise ValueError("至少需要一个正整数题量档位")
        if len(set(sizes)) != len(sizes):
            raise ValueError("题量档位不能重复")
        self.sizes = tuple(sorted(sizes))
        self.rng = rng if rng is not None else Random()

    def choose_data_size(
        self, client: Client, segment_id: int, *, max_size: int | None = None
    ) -> int:
        """返回本段每轮题量。首段随机选档，同一段重复调用沿用原选择。"""
        if type(segment_id) is not int or segment_id < 1:
            raise ValueError("段号必须是正整数")
        history = client.settlements
        last = history[-1]["segment_id"] if history else 0
        if segment_id <= last:
            raise ValueError("已结算的段不能重新选档")
        if (
            client.selected_segment_id > last
            and segment_id != client.selected_segment_id
        ):
            raise ValueError("上一段尚未记录结果，不能重新选档")

        allowed = tuple(d for d in self.sizes if max_size is None or d <= max_size)
        if not allowed:
            raise ValueError("剩余新题不足以完成最低档的一整段训练")
        if segment_id == client.selected_segment_id:
            size = client.data_size
        else:
            size = (
                self._next_size(history, allowed)
                if history
                else self.rng.choice(allowed)
            )
        if type(size) is not int or size not in allowed:
            raise ValueError("所选题量不在可选档位内")
        if not history:
            client.initial_size = size
        client.segment_id = segment_id
        client.selected_segment_id = segment_id
        client.data_size = size
        return size

    def record_result(
        self,
        client: Client,
        segment_id: int,
        *,
        won: bool,
        net_profit: Decimal | None = None,
    ) -> None:
        """每个已完成段记录一次。中标传整段净收益，落标记零，未启动的段不调用。"""
        row = self._result(client, segment_id, won=won, net_profit=net_profit)
        client.settlements.append(row)

    def _result(
        self, client: Client, segment_id: int, *, won: bool, net_profit: Decimal | None
    ) -> dict[str, Any]:
        if (
            type(segment_id) is not int
            or segment_id < 1
            or segment_id != client.segment_id
            or segment_id != client.selected_segment_id
        ):
            raise ValueError("段号与当前选档不一致")
        if client.settlements and segment_id <= client.settlements[-1]["segment_id"]:
            raise ValueError("本段已记录结果")
        if client.data_size not in self.sizes:
            raise ValueError("本段题量不在可选档位内")
        if type(won) is not bool:
            raise ValueError("中标结果必须是布尔值")
        if not won and net_profit is None:
            net_profit = Decimal(0)
        if not isinstance(net_profit, Decimal) or not net_profit.is_finite():
            raise ValueError("净收益必须是有限的 Decimal 金额")
        if not won and net_profit != 0:
            raise ValueError("落标段的净收益必须为零")
        return {
            "segment_id": segment_id,
            "data_size": client.data_size,
            "won": won,
            "net_profit": net_profit,
        }

    def prepare_settlement(
        self, client: Client, segment_id: int, *, payment: Decimal | None, cost: Decimal
    ) -> dict[str, Any]:
        """先为全员校验并生成反馈，成功结算后再一起写入各端历史。"""
        won = payment is not None
        if not won:
            payment = Decimal(0)
        for amount in (payment, cost):
            if not isinstance(amount, Decimal) or not amount.is_finite() or amount < 0:
                raise ValueError("支付与申报成本必须是非负有限金额")
        incurred = cost if won else Decimal(0)
        row = self._result(client, segment_id, won=won, net_profit=payment - incurred)
        same = [r for r in client.settlements if r["data_size"] == client.data_size]
        same.append(row)
        trials = len(same)
        wins = sum(r["won"] for r in same)
        return {
            **row,
            "payment": payment,
            "cost": cost,
            "incurred_cost": incurred,
            "trials": trials,
            "wins": wins,
            "win_rate": wins / trials,
            "mean_profit": sum(r["net_profit"] for r in same) / trials,
        }

    @abstractmethod
    def _next_size(
        self, history: Sequence[dict[str, Any]], allowed: Sequence[int]
    ) -> int:
        """根据本端按段排列的非空历史，选择下一段每轮题量。"""
        ...
