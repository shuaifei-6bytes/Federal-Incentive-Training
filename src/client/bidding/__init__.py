"""客户端按模型价格计算整段报价。

段首选档后，对单题总输入中的未命中 X 和缓存命中 C 分别计费，另收输出 Y 的费用。

    adjustment.choose_data_size(client, segment_id)
    offer = CostBasedStrategy().quote(
        client, skill_length=server.skill_token_count,
        extra_input_tokens=X + C - server.skill_token_count,
        cached_input_tokens=C, output_tokens=Y,
    )
    bids[offer.client_id] = offer.bid
    data_sizes[offer.client_id] = offer.total_data_size

同一次实验可复用策略实例。
"""

from .pricing import ModelPricing, TokenPrices
from .strategy import BiddingStrategy, CostBasedStrategy, SegmentBid

__all__ = [
    "BiddingStrategy",
    "CostBasedStrategy",
    "ModelPricing",
    "SegmentBid",
    "TokenPrices",
]
