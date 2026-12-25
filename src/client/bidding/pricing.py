"""按调用平台、模型、单次请求输入量和预计时段查本地价格表。"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml


DEFAULT_PRICE_FILE = (
    Path(__file__).resolve().parents[3] / "configs/clients/model_prices.yaml"
)
BEIJING = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class TokenPrices:
    """人民币元/百万 Token。只提供两项单价的旧表仅可用于无缓存报价。"""

    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal | None = None

    def cost(
        self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0
    ) -> Decimal:
        """input_tokens 含缓存命中量，与模型上报的 TokenUsage 口径一致。"""
        if any(
            type(n) is not int or n < 0
            for n in (input_tokens, output_tokens, cached_input_tokens)
        ):
            raise ValueError("输入、输出和缓存命中 Token 数必须是非负整数")
        if cached_input_tokens > input_tokens:
            raise ValueError("cached_input_tokens 不能超过单题总输入 Token 数")
        if cached_input_tokens and self.cached_input_per_million is None:
            raise ValueError("当前价格档缺少缓存命中单价")
        uncached = input_tokens - cached_input_tokens
        return (
            uncached * self.input_per_million
            + cached_input_tokens * (self.cached_input_per_million or Decimal(0))
            + output_tokens * self.output_per_million
        ) / 1_000_000


def _is_peak(schedule: str, at: datetime, is_holiday: bool) -> bool:
    local = at.astimezone(BEIJING) if at.tzinfo else at
    hour = local.hour
    if schedule == "dashscope":
        return 8 <= hour < 22
    if schedule == "deepseek":
        weekday = local.weekday() < 5 and not is_holiday
        return weekday and (9 <= hour < 12 or 14 <= hour < 18)
    raise ValueError(f"未知的分时计费规则 {schedule}")


class ModelPricing:
    """一次加载本地价格表。未指定时刻时沿用实验价格表的闲时口径。"""

    def __init__(self, path: Path = DEFAULT_PRICE_FILE) -> None:
        self._providers = yaml.safe_load(path.read_text(encoding="utf-8"))

    def lookup(
        self,
        base_url: str,
        model: str,
        input_tokens: int,
        *,
        at: datetime | None = None,
        is_holiday: bool = False,
    ) -> TokenPrices:
        """at 为预计响应结束时刻，无时区时按北京时间。法定节假日由调用方标记。"""
        if type(input_tokens) is not int or input_tokens < 0:
            raise ValueError("单次输入 Token 数必须是非负整数")
        if not base_url or not model:
            raise ValueError("客户端缺少调用平台或模型名")
        try:
            entry = self._providers[base_url.rstrip("/")][model]
        except KeyError as exc:
            raise ValueError(f"该平台未配置模型 {model} 的单价") from exc

        if "tiers" in entry:
            tiers = entry["tiers"]
            limit = next((n for n in sorted(tiers) if input_tokens <= n), None)
            if limit is None:
                raise ValueError(f"{model} 单次输入量超出价格表范围")
            rates = tiers[limit]
        elif "schedule" in entry and (
            at is None or not _is_peak(entry["schedule"], at, is_holiday)
        ):
            rates = entry["off_peak"]
        else:
            rates = entry["standard"]

        if not isinstance(rates, list) or len(rates) not in (2, 3):
            raise ValueError(f"{model} 需配置输入、输出及可选的缓存命中单价")
        try:
            prices = [Decimal(str(value)) for value in rates]
        except InvalidOperation as exc:
            raise ValueError(f"{model} 单价格式错误") from exc
        if any(not price.is_finite() or price < 0 for price in prices):
            raise ValueError(f"{model} 单价必须是非负有限金额")
        return TokenPrices(*prices)
