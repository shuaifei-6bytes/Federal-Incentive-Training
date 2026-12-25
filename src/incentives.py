"""按段协调客户端选档、报价、服务器招募和结算。此模块不执行训练或模型请求。"""

from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from random import Random

from src.client.agent import ClientAgent
from src.client.bidding import CostBasedStrategy, SegmentBid
from src.client.client import Client
from src.client.data_adjustment import HistoryBasedStrategy
from src.common.parameters import ROUND_SIZES, ROUNDS_PER_SEGMENT
from src.common.records import save_json
from src.server.assessment import load_scores
from src.server.server import ClientRecord, Server

ROOT = Path(__file__).resolve().parents[1]


def _money(value, name: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} 需填写十进制金额") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{name} 需为非负有限金额")
    return amount


def _costs(client: Client, defaults: dict) -> dict:
    params = dict(defaults)
    params.update({k: v for k, v in client.cost_params.items() if v is not None})
    if params.get("fixed_cost") is not None and _money(
        params["fixed_cost"], "fixed_cost"
    ):
        raise ValueError("报价已取消 fixed_cost，请将反思开销分摊到单题 Token 数")
    params.setdefault("cached_input_tokens", 0)
    keys = ("extra_input_tokens", "cached_input_tokens", "output_tokens")
    for key in keys:
        if type(params.get(key)) is not int or params[key] < 0:
            raise ValueError(f"{client.client_id} 的 {key} 需填写非负整数")
    return {key: params[key] for key in keys}


class IncentiveTask:
    """每次任务独占预算和历史。只有已完成段会影响下一段决策。"""

    def __init__(
        self,
        config: dict,
        clients: dict[str, Client],
        server: Server,
        output: Path,
        *,
        simulation: bool,
        assess_first: bool = False,
    ):
        self.clients, self.server, self.output = clients, server, output
        self.simulation = simulation
        self.k = config.get("clients_per_round", 3)
        self.rounds = config.get("rounds_per_segment", ROUNDS_PER_SEGMENT)
        self.alpha = config.get("alpha", 0.2)
        if type(self.k) is not int or not 1 <= self.k < len(clients):
            raise ValueError("RABORN 的中标人数需为正整数且小于报价人数")
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("每段轮数需为正整数")
        if type(self.alpha) not in (float, int) or not 0 <= self.alpha <= 1:
            raise ValueError("执行能力权重 alpha 必须在 0 到 1 之间")
        seed = config.get("seed")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed 需为整数或 null")
        self.adjustment = HistoryBasedStrategy(rng=Random(seed))
        self.bidding = CostBasedStrategy()
        self.offers: dict[str, SegmentBid] = {}
        self.stop_reason = ""
        self.short_clients: list[str] = []
        server.remaining_budget = server.total_budget = _money(
            config.get("total_budget"), "total_budget"
        )
        server.clients = {
            cid: ClientRecord(cid, c.client_model, c.exec_score)
            for cid, c in clients.items()
        }
        if not assess_first:
            path = config.get("scores_path")
            if not path:
                raise ValueError(
                    "请提供 scores_path 或显式选择 --assess 进行一次初始化评估"
                )
            load_scores(server, ROOT / path, simulation=simulation)
        for cid, client in clients.items():
            record = server.clients[cid]
            score = record.exec_score
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError(f"{cid} 的 exec_score 需为 0 到 1 之间的正确率")
            client.exec_score, client.reflect_score = score, record.reflect_score
            client.cost_params = _costs(client, config.get("cost_defaults") or {})
            # 报价时按段首长度重新查价。这里先检查端点、模型和初始单价。
            unit_cost, _ = self.bidding.question_cost(
                client, skill_length=server.skill_token_count, **client.cost_params
            )
            if unit_cost == 0:
                raise ValueError(f"{cid} 的初始报价不能为零")

    def attach_scores(self, path: Path) -> None:
        load_scores(self.server, path, simulation=self.simulation)
        for cid, client in self.clients.items():
            record = self.server.clients[cid]
            client.exec_score, client.reflect_score = (
                record.exec_score,
                record.reflect_score,
            )

    def _stop(self, reason: str, agents: dict[str, ClientAgent]) -> None:
        self.server.is_final = True
        self.stop_reason = reason
        for agent in agents.values():
            agent.deferred = None
            agent.client.verify_patch = ""
            agent.client.is_final = True

    def recruit(
        self, agents: dict[str, ClientAgent], available: dict[str, int]
    ) -> dict[str, int] | None:
        """全员同步并申报。返回固定中标名单及每端每轮题量，未开段不产生反馈。"""
        server = self.server
        if server.is_final or server.current_segment is not None:
            raise ValueError("任务已结束或上一段尚未结算")
        segment_id = len(server.segment_history) + 1
        version = (segment_id - 1) * self.rounds
        for client in self.clients.values():
            client.client_skill = server.Server_history_skills / f"v{version}.md"
        if server.remaining_budget == 0:
            self._stop("budget_exhausted", agents)
            return None
        self.short_clients = [
            cid for cid in self.clients if available[cid] < self.rounds * ROUND_SIZES[0]
        ]
        if self.short_clients:
            # 设计要求全员竞价，不静默缩小候选集合，也不复用已训练的题。
            self._stop("insufficient_data", agents)
            return None
        self.offers = {}
        for cid, client in self.clients.items():
            self.adjustment.choose_data_size(
                client, segment_id, max_size=available[cid] // self.rounds
            )
            self.offers[cid] = self.bidding.quote(
                client,
                skill_length=server.skill_token_count,
                rounds_per_segment=self.rounds,
                **client.cost_params,
            )
        bids = {cid: offer.bid for cid, offer in self.offers.items()}
        totals = {cid: offer.total_data_size for cid, offer in self.offers.items()}
        selected = server.recruit_segment(
            segment_id,
            bids,
            totals,
            k=self.k,
            rounds_per_segment=self.rounds,
            alpha=self.alpha,
        )
        path = self.output / "auctions" / f"segment_{segment_id}.json"
        if selected is None:
            save_json(
                path,
                {
                    "segment_id": segment_id,
                    "status": "insufficient_budget",
                    "required_payment": server.rejected_payment,
                    "remaining_budget": server.remaining_budget,
                    "bids": bids,
                    "total_data_sizes": totals,
                    "skill_length": server.skill_token_count,
                },
            )
            self._stop("insufficient_budget", agents)
            return None
        segment = server.current_segment
        save_json(path, {"status": "recruited", **asdict(segment)})
        for cid, agent in agents.items():
            agent.begin_segment(self.rounds, won=cid in segment.winners)
        return {cid: segment.bids[cid].data_size for cid in segment.winners}

    def settle(self) -> None:
        server = self.server
        segment = server.current_segment
        if segment is None:
            raise ValueError("没有待结算的段")
        sid = segment.segment_id
        rows = {}
        for cid, client in self.clients.items():
            offer, bid = self.offers[cid], segment.bids[cid]
            if client.data_size != bid.data_size or offer.bid != bid.bid:
                raise ValueError(f"{cid} 的结算题量或报价与段首不一致")
            rows[cid] = self.adjustment.prepare_settlement(
                client,
                sid,
                payment=segment.payments.get(cid),
                cost=offer.estimated_cost,
            )
            rows[cid]["prices"] = asdict(offer.prices)

        def persist(completed):
            save_json(
                self.output / "settlements" / f"segment_{sid}.json",
                {
                    "segment_id": sid,
                    "budget_before": completed.budget_before,
                    "remaining_budget": completed.budget_after,
                    "total_payment": completed.total_payment,
                    "total_quality": completed.total_quality,
                    "cumulative_quality": completed.cumulative_quality,
                    "clients": rows,
                },
            )

        server.settle_segment(sid, persist=persist)
        for cid, row in rows.items():
            self.clients[cid].settlements.append(row)

    def summary(self) -> dict:
        server = self.server
        return {
            "segments": len(server.segment_history),
            "stop_reason": self.stop_reason,
            "short_clients": self.short_clients,
            "total_budget": server.total_budget,
            "remaining_budget": server.remaining_budget,
            "total_payment": server.total_budget - server.remaining_budget,
            "cumulative_quality": server.cumulative_quality,
            "clients_per_round": self.k,
            "rounds_per_segment": self.rounds,
        }
