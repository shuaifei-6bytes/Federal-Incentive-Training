"""仅检查客户端做题时的可见正文。流中不会保存或拼接隐藏推理。"""

import json
import re


MAX_NESTING = 16
_FORMULA = re.compile(r'"formula"\s*:\s*"((?:[^"\\]|\\.)*)')
_NESTED = re.compile(r"\b([A-Z_][A-Z0-9_.]{0,63}\()(?:\1){" + str(MAX_NESTING) + r"}")
_REPEATED = re.compile(r"(.{24,128}?)\1{3}")


class GenerationStopped(RuntimeError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class WorkStream:
    """跨分片检查同一条公式，避免将相邻 edit 或 values 中的重复数据判为循环。"""

    def __init__(self, limit):
        self.limit = limit
        self.text = ""
        self.usage = {}
        self.finish_reason = None
        self.streamed = False
        self._checked = 0

    def _check_formulas(self, final=False):
        # 保留跨分片的公式，较重的长片段检查只定期执行。
        check_fragment = final or len(self.text) - self._checked >= 64
        if check_fragment:
            self._checked = len(self.text)
        for match in _FORMULA.finditer(self.text):
            formula = re.sub(r"\s+", "", match[1]).upper()
            nested = _NESTED.search(formula)
            if nested:
                raise GenerationStopped(
                    "repetition",
                    f"{nested[1][:-1]} 连续无参数嵌套超过 {MAX_NESTING} 层",
                )
            if check_fragment and len(formula) >= 96:
                for repeat in _REPEATED.finditer(formula):
                    # 纯函数名和左括号只按上面的 17 层阈值判定。
                    if "(" in repeat[1] and re.search(r"[,;)+*/&^=<>-]", repeat[1]):
                        raise GenerationStopped(
                            "repetition", "同一长公式片段连续重复至少四次"
                        )

    def feed(self, chunk):
        if chunk.get("error"):
            raise GenerationStopped("transport", "模型流返回错误")
        if chunk.get("usage"):
            self.usage.update(chunk["usage"])
        choices = chunk.get("choices") or []
        if choices:
            choice = choices[0]
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            message = choice.get("delta") or choice.get("message") or {}
            part = message.get("content") or ""
            if not isinstance(part, str):
                raise GenerationStopped("invalid_json", "模型未返回文本正文")
            self.text += part
            if self.text.lstrip() and not self.text.lstrip().startswith("{"):
                raise GenerationStopped(
                    "invalid_json", "正文首个非空字符不是 JSON 对象起始符"
                )
            # 防止不遵守 max_tokens 且不报告用量的接口无限输出。
            if len(self.text) > self.limit * 16:
                raise GenerationStopped("truncated", "正文异常过长，客户端截断")
            if "(" in part or len(self.text) - self._checked >= 64:
                self._check_formulas()
        used = int(self.usage.get("completion_tokens") or 0)
        if used > self.limit or (used == self.limit and not self.finish_reason):
            raise GenerationStopped("truncated", "接口报告输出超限，客户端截断")

    async def read(self, response):
        # 部分兼容网关忽略 stream=True，整包返回 JSON。仍检查正文，不再追加请求。
        if "application/json" in response.headers.get("content-type", "").lower():
            await response.aread()
            self.feed(response.json())
        else:
            self.streamed = True
            done = False
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                if data:
                    self.feed(json.loads(data))
            if not done and not self.finish_reason:
                raise GenerationStopped("transport", "响应流提前中断")
        if self.finish_reason == "length":
            raise GenerationStopped("truncated", "模型输出被截断")
        self._check_formulas(final=True)
        try:
            json.loads(self.text)
        except (ValueError, RecursionError) as exc:
            raise GenerationStopped(
                "invalid_json", "正文为空或含不完整、额外的 JSON 内容"
            ) from exc
        return {
            "usage": self.usage,
            "choices": [
                {"message": {"content": self.text}, "finish_reason": self.finish_reason}
            ],
        }
