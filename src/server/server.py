"""服务器状态和训练段招募入口。"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.common.skill_tokens import SKILL_MAX_TOKENS

from .auction import InsufficientBudgetError, RABORNStrategy, RecruitedClient


@dataclass
class ClientRecord:
    client_id: str
    client_model: dict[str, Any]
    exec_score: float | None = None
    reflect_score: float | None = None


@dataclass
class Bid:
    segment_id: int
    client_id: str
    data_size: int  # 段内每轮题量
    skill_length: int
    bid: Decimal
    quality: float


@dataclass
class PatchSubmission:
    client_id: str
    round_id: int
    patch: str
    received_order: int


@dataclass
class SegmentState:
    segment_id: int
    bids: dict[str, Bid] = field(default_factory=dict)
    winners: list[str] = field(default_factory=list)
    payments: dict[str, Decimal] = field(default_factory=dict)
    total_payment: Decimal = Decimal("0")
    total_quality: float = 0.0
    rounds_per_segment: int = 5
    budget_before: Decimal = Decimal("0")
    budget_after: Decimal | None = None
    cumulative_quality: float | None = None


@dataclass
class RoundState:
    round_id: int
    received_patches: list[PatchSubmission] = field(default_factory=list)
    merged_patch: str = ""
    skill_version: int = 0
    skill_token_count: int = 0
    is_segment_end: bool = False
    retest_acks: set[str] = field(default_factory=set)


@dataclass
class Server:
    # 固定信息
    server_model: dict[str, Any]
    server_prompt: Path
    rewrite_prompt: Path
    Server_history_skills: Path
    server_max_token: int = SKILL_MAX_TOKENS

    # 全局状态
    total_budget: Decimal = Decimal("0")
    remaining_budget: Decimal = Decimal("0")
    cumulative_quality: float = 0.0
    clients: dict[str, ClientRecord] = field(default_factory=dict)
    current_skill: str = ""
    skill_token_count: int = 0
    current_segment: SegmentState | None = None
    current_round: RoundState | None = None
    is_final: bool = False
    rejected_payment: Decimal | None = None

    # 历史记录
    segment_history: dict[int, SegmentState] = field(default_factory=dict)
    round_history: dict[int, RoundState] = field(default_factory=dict)

    def recruit_segment(
        self,
        segment_id: int,
        bids: Mapping[str, Decimal],
        data_sizes: Mapping[str, int],
        *,
        k: int = 3,
        rounds_per_segment: int = 5,
        alpha: float = 0.2,
    ) -> list[RecruitedClient] | None:
        """按整段报价和总题量招募。余额不足返回 None，扣款和累计质量留到段末。"""
        if self.is_final:
            raise ValueError("训练已结束，不能再次招募")
        if type(segment_id) is not int or segment_id < 1:
            raise ValueError("段号必须是正整数")
        if self.current_segment is not None:
            raise ValueError("当前段尚未结算，不能覆盖中标名单")
        if segment_id != len(self.segment_history) + 1:
            raise ValueError("段号必须紧接上一个已结算段")
        if self.segment_history and (
            self.segment_history[segment_id - 1].rounds_per_segment
            != rounds_per_segment
        ):
            raise ValueError("同一任务的每段轮数必须固定")
        if bids.keys() != self.clients.keys():
            raise ValueError("报价名单与服务器登记的客户端不一致")
        auction = RABORNStrategy(
            k,
            self.remaining_budget,
            self.clients,
            rounds_per_segment=rounds_per_segment,
            alpha=alpha,
        )
        try:
            selected = auction.recruit(bids, data_sizes)
        except InsufficientBudgetError as exc:
            self.rejected_payment = exc.required
            self.current_segment = None
            self.is_final = True
            return None

        self.current_segment = SegmentState(
            segment_id=segment_id,
            rounds_per_segment=rounds_per_segment,
            budget_before=self.remaining_budget,
            bids={
                cid: Bid(
                    segment_id=segment_id,
                    client_id=cid,
                    data_size=data_sizes[cid] // rounds_per_segment,
                    skill_length=self.skill_token_count,
                    bid=bid,
                    quality=auction.qualities[cid],
                )
                for cid, bid in bids.items()
            },
            winners=[client.client_id for client in selected],
            payments={client.client_id: client.payment for client in selected},
            total_payment=sum((client.payment for client in selected), Decimal("0")),
            total_quality=sum(auction.qualities[c.client_id] for c in selected),
        )
        return selected

    def acknowledge_retest(self, segment_id: int, round_id: int, cid: str) -> None:
        """仅接受当前轮中标端回执。重复回执不增加人数。"""
        segment, current = self.current_segment, self.current_round
        if (
            segment is None
            or segment.segment_id != segment_id
            or current is None
            or current.round_id != round_id
            or current.skill_version != round_id
            or (round_id - 1) // segment.rounds_per_segment + 1 != segment_id
            or cid not in segment.winners
        ):
            raise ValueError("复测回执的段号、轮号或客户端不匹配")
        current.retest_acks.add(cid)

    def settle_segment(
        self, segment_id: int, *, persist: Callable[[SegmentState], None] | None = None
    ) -> SegmentState:
        """全段所有中标端均已复测，才按段首承诺的临界支付扣款一次。"""
        segment = self.current_segment
        if (
            segment is None
            or segment.segment_id != segment_id
            or segment_id in self.segment_history
        ):
            raise ValueError("没有匹配的待结算段，不能重复结算")
        end = segment_id * segment.rounds_per_segment
        winners = set(segment.winners)
        if self.current_round is None or self.current_round.round_id != end:
            raise ValueError("本段尚未完成最后一轮")
        for k in range(end - segment.rounds_per_segment + 1, end + 1):
            state = self.round_history.get(k)
            if (
                state is None
                or state.round_id != k
                or state.skill_version != k
                or state.is_segment_end != (k == end)
                or state.retest_acks != winners
            ):
                raise ValueError(f"第 {k} 轮存档或复测回执不完整")
        if (
            not winners
            or segment.payments.keys() != winners
            or any(p < segment.bids[cid].bid for cid, p in segment.payments.items())
            or sum(segment.payments.values(), Decimal(0)) != segment.total_payment
            or self.remaining_budget != segment.budget_before
            or segment.total_payment > self.remaining_budget
        ):
            raise ValueError("本段支付明细或预算记录不一致")
        completed = replace(
            segment,
            budget_after=self.remaining_budget - segment.total_payment,
            cumulative_quality=self.cumulative_quality + segment.total_quality,
        )
        # 先持久化整段账单。若写入失败，保留待结算状态和原余额。
        if persist is not None:
            persist(completed)
        self.remaining_budget = completed.budget_after
        self.cumulative_quality = completed.cumulative_quality
        self.segment_history[segment_id] = completed
        self.current_segment = None
        return completed
