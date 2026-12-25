"""评估专用模型接口。一次 chat 对应一次请求，流式检查仅由客户端做题显式启用。"""

from __future__ import annotations

import asyncio
import json

import httpx

from src.client.assessment.runner import TokenUsage
from src.client.training.runner import ModelResponse


def reported_usage(usage):
    cache = usage.get("prompt_tokens_details") or {}
    return TokenUsage(
        input_tokens=int(usage.get("prompt_tokens") or 0),
        cached_input_tokens=int(
            cache.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        ),
        output_tokens=int(usage.get("completion_tokens") or 0),
        call_count=1,
    )


class ModelError(RuntimeError):
    def __init__(self, message, usage=None, partial_content=None):
        super().__init__(message)
        self.token_usage = usage or TokenUsage(call_count=1)
        self.partial_content = partial_content or ""


class ChatModel:
    def __init__(self, api_key: str, request_timeout: float, *, transport=None):
        self._api_key = api_key
        self.request_timeout = request_timeout
        self.transport = transport

    @staticmethod
    def _check_status(response):
        if response.status_code in (408, 504):
            raise TimeoutError("模型请求超时")
        if response.status_code != 200:
            raise ModelError(f"模型接口 HTTP {response.status_code}")

    async def _request(self, url, body, seconds, stream=None):
        async with httpx.AsyncClient(
            transport=self.transport, timeout=seconds, trust_env=False
        ) as http:
            headers = {"Authorization": f"Bearer {self._api_key}"}
            if stream is not None:
                async with http.stream(
                    "POST", url, json=body, headers=headers
                ) as response:
                    self._check_status(response)
                    return await stream.read(response)
            response = await http.post(url, json=body, headers=headers)
            self._check_status(response)
            return response.json()

    def chat(self, client, messages, max_tokens, remaining, *, stream=None):
        config = client.client_model
        body = {
            **(config.get("extra_body") or {}),
            "model": config["model"],
            "temperature": config.get("temperature", 0),
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": stream is not None,
        }
        if stream is not None:
            body["stream_options"] = {"include_usage": True}
        url = config["base_url"].rstrip("/") + "/chat/completions"
        seconds = min(self.request_timeout, remaining)
        if seconds <= 0:
            raise TimeoutError("客户端评估总时限已到")
        try:
            data = asyncio.run(
                asyncio.wait_for(self._request(url, body, seconds, stream), seconds)
            )
            tokens = reported_usage(data.get("usage") or {})
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            if choice.get("finish_reason") == "length":
                raise ModelError("模型输出被截断", tokens, partial_content=text)
            if not isinstance(text, str) or not text.strip():
                raise ModelError("模型返回空内容", tokens, partial_content=text)
            return ModelResponse(text.strip(), tokens)
        except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) as exc:
            error = TimeoutError("模型请求超时")
            error.token_usage = TokenUsage(call_count=1)
            raise error from exc
        except httpx.HTTPError as exc:
            raise ModelError(f"模型请求失败：{type(exc).__name__}") from exc
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ModelError("模型响应结构异常") from exc


class OfflineModel:
    """固定操作用于走通工作簿和版本流程，调用量为零。"""

    def chat(self, client, messages, max_tokens, remaining):
        data = json.loads(messages[-1]["content"])
        if "questions" in data:
            text = (
                "# Excel 解题规则\n\n"
                "1. 离线模拟时核对工作表名称、目标区域和输出类型。\n"
                "2. 公式填充前检查相对引用和绝对引用方向。"
            )
        else:
            text = json.dumps(
                {
                    "edits": [
                        {**target, "value": "OFFLINE_TEST"}
                        for target in data["targets"]
                    ]
                }
            )
        return ModelResponse(text)
