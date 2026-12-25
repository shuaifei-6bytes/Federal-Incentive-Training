"""根据合并补丁生成一份完整的全局 Skill。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.client.assessment.runner import TokenUsage
from src.common.skill_tokens import count_skill_tokens, normalize_skill
from src.server.server import Server

from ._model import ServerModelGateway, TokenCounter, call_model


@dataclass
class RewriteResult:
    new_skill: str = ""
    skill_token_count: int = 0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    success: bool = False
    error: str = ""


def rewrite_skill(
    current_skill: str,
    merged_patch: str,
    *,
    server: Server,
    model_gateway: ServerModelGateway,
    token_counter: TokenCounter = count_skill_tokens,
) -> RewriteResult:
    """有补丁时调用一次模型，空补丁原样保留旧版，包括空白和换行。"""
    result = RewriteResult()
    try:
        limit = server.server_max_token
        if limit < 1:
            raise ValueError("server_max_token 必须大于 0")
        skill = current_skill
        if merged_patch.strip():
            edits = [
                json.loads(line) for line in merged_patch.splitlines() if line.strip()
            ]
            skill = call_model(
                model_gateway,
                server.server_model,
                server.rewrite_prompt,
                {
                    "current_skill": current_skill,
                    "merged_patch": edits,
                    "server_max_token": limit,
                },
                limit,
                result.token_usage,
            )
            skill = normalize_skill(skill)
            if not skill:
                raise ValueError("模型返回空 Skill")
            if skill.startswith("```") and skill.endswith("```"):
                raise ValueError("模型用代码围栏包裹了整篇 Skill")
            if _looks_like_patch(skill):
                raise ValueError("改写返回了补丁，缺少完整 Skill 正文")

        # API 的 output_tokens 可能包含推理消耗，不能拿它当作存档正文长度。
        count = token_counter(skill)
        if count < 0 or (skill.strip() and count == 0):
            raise ValueError("Skill 正文 token 计数无效")
        if count > limit:
            raise ValueError(f"Skill 正文为 {count} token，超过上限 {limit}")
        result.new_skill = skill
        result.skill_token_count = count
        result.success = True
    except Exception as exc:
        result.error = f"改写失败，{type(exc).__name__}: {exc}"
    return result


def _looks_like_patch(text: str) -> bool:
    """防止把模型回显的 JSON、JSONL 或操作数组当成 Markdown 归档。"""
    if not text.startswith(("{", "[")):
        return False
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError:
            return False
    return isinstance(data, (list, dict))
