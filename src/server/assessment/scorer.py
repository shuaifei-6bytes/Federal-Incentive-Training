"""以无 Skill 作答为基准，按每题改变对错的客户端数赋权。"""

from dataclasses import dataclass
from math import sqrt


@dataclass
class ScoreReport:
    clients: dict
    questions: dict
    weight_sum: float

    @property
    def discriminative(self) -> bool:
        return self.weight_sum > 0


def calculate_reflect_scores(
    baseline: dict[str, int], results: dict[str, dict[str, int]]
) -> ScoreReport:
    """行是客户端，列按题号对齐。输入必须是完整的二值矩阵。"""
    if not baseline or not results:
        raise ValueError("基准和客户端结果均不能为空")
    for row in [baseline, *results.values()]:
        if row.keys() != baseline.keys():
            raise ValueError("基准与各端题号必须完全一致")
        if any(
            type(value) not in (bool, int) or value not in (0, 1)
            for value in row.values()
        ):
            raise ValueError("每题只接受 0 或 1，缺失结果不能当作答错")

    m, n = len(results), len(baseline)
    questions = {}
    totals = dict.fromkeys(results, 0.0)
    weight_sum = 0.0
    for qid, base in baseline.items():
        delta = {cid: row[qid] - base for cid, row in results.items()}
        k = sum(abs(d) for d in delta.values())
        weight = sqrt((m + 1 - k) / (m * k)) if k else 0.0
        questions[qid] = {"baseline": base, "delta": delta, "k": k, "weight": weight}
        weight_sum += weight
        for cid, d in delta.items():
            totals[cid] += weight * d

    clients = {}
    baseline_correct = sum(baseline.values())
    for cid, row in results.items():
        improved = sum(row[q] > baseline[q] for q in baseline)
        degraded = sum(row[q] < baseline[q] for q in baseline)
        correct = sum(row.values())
        raw = totals[cid] / weight_sum if weight_sum else 0.0
        clients[cid] = {
            "total_questions": n,
            "baseline_correct": baseline_correct,
            "skill_correct": correct,
            "accuracy": correct / n,
            "improved_questions": improved,
            "degraded_questions": degraded,
            "unchanged_questions": n - improved - degraded,
            "raw_score": raw,
            "reflect_score": max(0.0, raw),
        }
    return ScoreReport(clients, questions, weight_sum)
