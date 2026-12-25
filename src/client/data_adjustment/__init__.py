"""客户端按段选择每轮题量，段末仅记录已知的中标结果和净收益。"""

from .base import DataAdjustmentStrategy
from .history import HistoryBasedStrategy

__all__ = ["DataAdjustmentStrategy", "HistoryBasedStrategy"]
