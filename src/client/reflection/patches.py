"""本地合并、限长和复测后的验证反思。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.client.assessment.runner import TokenUsage
from src.client.client import Client
from src.client.training.runner import ModelGateway, RoundTrainingResult
from .engine import TokenCounter, validate_patch


def records_for(batch: RoundTrainingResult) -> list[dict]:
    return [
        json.loads(q.record_path.read_text(encoding="utf-8")) for q in batch.questions
    ]


@dataclass
class LocalPatch:
    text: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    warnings: list[str] = field(default_factory=list)
    compressed: bool = False


class PatchManager:
    def __init__(self, gateway: ModelGateway, counter: TokenCounter):
        self.gateway = gateway
        self.counter = counter

    def _generate(
        self,
        client: Client,
        prompt_path: Path,
        data: dict,
        limit: int,
        result: LocalPatch,
    ) -> str:
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(f"缺少提示词正文 {prompt_path}")
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {**data, "max_tokens": limit}, ensure_ascii=False
                ),
            },
        ]
        try:
            response = self.gateway.chat(client, messages, limit)
        except Exception as exc:
            result.usage.add(getattr(exc, "token_usage", TokenUsage(call_count=1)))
            result.warnings.append(f"{prompt_path.name} 调用失败，{exc}")
            return ""
        result.usage.add(response.token_usage)
        return response.content.strip()

    def _fit(self, text: str, skill: str, limit: int, result: LocalPatch) -> str:
        """保留完整、可定位的 JSON 行，不按字符截断。"""
        kept = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line in kept:
                continue
            check = validate_patch(line, skill, self.counter(line), limit)
            if not check.valid:
                result.warnings.extend(check.errors)
                continue
            if self.counter("\n".join([*kept, line])) > limit:
                result.warnings.append("达到长度上限，舍弃剩余建议")
                break
            kept.append(line)
        return "\n".join(kept)

    def pack(self, client: Client, skill: str) -> LocalPatch:
        result = LocalPatch()
        limit = client.patch_max_token
        parts = [client.train_patch, client.verify_patch]
        merged = "\n".join(part for part in parts if part)
        if self.counter(merged) > limit:
            result.compressed = True
            compressed = self._generate(
                client,
                client.compress_prompt,
                {
                    "current_skill": skill,
                    "train_patch": client.train_patch,
                    "verify_patch": client.verify_patch,
                },
                limit,
                result,
            )
            result.text = self._fit(compressed, skill, limit, result)
        if not result.text:
            result.text = self._fit(merged, skill, limit, result)
        return result

    def verify(
        self,
        client: Client,
        train: RoundTrainingResult,
        retest: RoundTrainingResult,
        old_skill: str,
        new_skill: str,
        has_next_round: bool,
    ) -> LocalPatch:
        result = LocalPatch()
        if (
            train.round_id != retest.round_id
            or train.question_ids != retest.question_ids
        ):
            raise ValueError("首次作答和复测记录未对齐")
        if not has_next_round or retest.correct_count >= train.correct_count:
            return result
        pairs = [
            {"question_id": a["question_id"], "train": a, "retest": b}
            for a, b in zip(records_for(train), records_for(retest), strict=True)
        ]
        limit = client.verify_patch_max_token
        text = self._generate(
            client,
            client.verify_prompt,
            {
                "round_id": train.round_id,
                "old_skill": old_skill,
                "new_skill": new_skill,
                "pairs": pairs,
            },
            limit,
            result,
        )
        result.text = self._fit(text, new_skill, limit, result)
        return result
