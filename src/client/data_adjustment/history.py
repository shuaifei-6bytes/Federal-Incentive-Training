"""根据历史中标率和平均净收益调整题量。"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .base import DataAdjustmentStrategy


@dataclass
class _SizeStats:
    trials: int = 0
    wins: int = 0
    total_profit: Fraction = Fraction(0)

    @property
    def win_rate(self) -> Fraction:
        return Fraction(self.wins, self.trials)

    @property
    def mean_profit(self) -> Fraction:
        return self.total_profit / self.trials


class HistoryBasedStrategy(DataAdjustmentStrategy):
    """中标后比较平均净收益，落标后优先提高中标率。完全并列时取较小档。"""

    def _next_size(
        self, history: Sequence[dict[str, Any]], allowed: Sequence[int]
    ) -> int:
        stats: dict[int, _SizeStats] = {}
        for row in history:
            size = row["data_size"]
            if size not in self.sizes:
                raise ValueError("历史题量不在可选档位内")
            record = stats.setdefault(size, _SizeStats())
            record.trials += 1  # 落标也计入中标率和平均净收益的分母。
            if row["won"]:
                record.wins += 1
                record.total_profit += Fraction(row["net_profit"])

        # 只在可完成整段训练的档位间比较。旧档不可用且没有可比历史时降到可用上限。
        stats = {d: s for d, s in stats.items() if d in allowed}
        current = history[-1]["data_size"]
        if current not in allowed:
            if not stats:
                return allowed[-1]
            if history[-1]["won"]:
                return max(stats, key=lambda d: (stats[d].mean_profit, -d))
            if not any(s.wins for s in stats.values()):
                return next(
                    (d for d in reversed(allowed) if d not in stats), allowed[-1]
                )
            return max(
                stats, key=lambda d: (stats[d].win_rate, stats[d].mean_profit, -d)
            )
        index = allowed.index(current)
        # 探索步长是一个相邻档位，即使相邻档的题量差不同也适用。
        lower = allowed[index - 1] if index > 0 else None
        higher = allowed[index + 1] if index + 1 < len(allowed) else None

        if history[-1]["won"]:
            best = max(stats, key=lambda d: (stats[d].mean_profit, -d))
            if stats[current].mean_profit < stats[best].mean_profit:
                return best
            for size in (higher, lower):
                if size is not None and size not in stats:
                    return size
            return current

        if any(s.wins for s in stats.values()):
            return max(
                stats, key=lambda d: (stats[d].win_rate, stats[d].mean_profit, -d)
            )

        if lower is not None and lower not in stats:
            return lower
        return next((d for d in allowed if d not in stats), current)
