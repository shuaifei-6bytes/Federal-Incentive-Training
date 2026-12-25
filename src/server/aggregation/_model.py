"""聚合和改写共用服务器模型，提示词和调用用量分别传入。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Protocol

from src.client.assessment.runner import TokenUsage
from src.client.training.runner import ModelResponse


TokenCounter = Callable[[str], int]


class ServerModelGateway(Protocol):
    """网关须在响应截断、请求失败时抛出异常。"""

    def chat(
        self,
        model_config: dict[str, Any],
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> ModelResponse: ...


def call_model(
    gateway: ServerModelGateway,
    model_config: dict[str, Any],
    prompt_path: Path,
    payload: dict[str, Any],
    max_tokens: int,
    usage: TokenUsage,
) -> str:
    prompt = Path(prompt_path).read_text(encoding="utf-8-sig").strip()
    if not prompt:
        raise ValueError(f"服务器提示词为空 {prompt_path}")
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = gateway.chat(model_config, messages, max_tokens)
    usage.add(response.token_usage)
    if not response.token_usage.call_count:
        usage.call_count += 1
    if getattr(response, "finish_reason", None) not in (None, "stop"):
        raise ValueError(f"模型未正常结束，finish_reason={response.finish_reason}")
    content = response.content.strip()
    if not content:
        raise ValueError("服务器模型返回空正文")
    return content
