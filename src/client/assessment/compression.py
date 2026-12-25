"""按完整 Skill 计数，只允许原客户端精简本批新增或修改的规则。"""

import json
import time
from dataclasses import asdict

from src.common.skill_tokens import (
    SKILL_ENCODING,
    SKILL_MAX_TOKENS,
    SKILL_TARGET_TOKENS,
    SKILL_TOKEN_BASIS,
    count_skill_tokens,
)

from .model import ModelError
from .revisions import apply_edits, read_array
from .runner import ReflectionResult, TokenUsage, _save


COMPRESSION_TARGETS = (SKILL_TARGET_TOKENS, 1200, 900, 600)
COMPRESS_MAX_TOKENS = 4096  # 请求允许的输出空间，重试只调低正文目标。


def compress_if_needed(
    client, model, version, reply, deadline, *, previous
) -> ReflectionResult:
    text = reply.skill_text.strip()
    current = count_skill_tokens(text)
    if current <= SKILL_MAX_TOKENS:
        return reply

    usage = reply.token_usage
    edits = reply.edits or []
    if not any("text" in edit for edit in edits):
        raise ModelError("本批没有可以精简的规则，无法在修订范围内压缩", usage)
    prompt = client.compress_prompt.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ModelError("压缩提示词为空", usage)
    for attempt, target in enumerate(COMPRESSION_TARGETS, start=1):
        suffix = f"v{version}_{attempt}"
        folder = client.question_record
        (folder / f"压缩前技能_{suffix}.md").write_text(text, encoding="utf-8")
        data = {
            "skill": text,
            "texts": [edit["text"] for edit in edits if "text" in edit],
            "current_tokens": current,
            "max_tokens": SKILL_MAX_TOKENS,
            "target_tokens": target,
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        record = {
            "client_id": client.client_id,
            "model": client.client_model["model"],
            "version": version,
            "attempt": attempt,
            "before_tokens": current,
            "after_tokens": None,
            "skill_token_basis": SKILL_TOKEN_BASIS,
            "limit": SKILL_MAX_TOKENS,
            "target_tokens": target,
            "output_limit": COMPRESS_MAX_TOKENS,
        }
        path = folder / f"技能压缩_{suffix}.json"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelError("压缩时已达到客户端评估总时限", usage)
        try:
            response = model.chat(client, messages, COMPRESS_MAX_TOKENS, remaining)
            try:
                texts = read_array(response.content, "texts")
                if len(texts) != len(data["texts"]):
                    raise ValueError("压缩不得改变可编辑规则的条数")
                replacements = iter(texts)
                revised = [
                    {**edit, "text": next(replacements)} if "text" in edit else edit
                    for edit in edits
                ]
                candidate = apply_edits(previous, revised)
            except ValueError as exc:
                usage.add(response.token_usage)
                record.update(
                    status="failed",
                    error=str(exc),
                    token_usage=asdict(response.token_usage),
                )
                _save(path, record)
                continue
        except (ModelError, TimeoutError) as exc:
            failed = getattr(exc, "token_usage", None) or TokenUsage(call_count=1)
            usage.add(failed)
            record.update(status="failed", error=str(exc), token_usage=asdict(failed))
            _save(path, record)
            if not isinstance(exc, TimeoutError) and str(exc) not in (
                "模型输出被截断",
                "模型返回空内容",
            ):
                raise ModelError(str(exc), usage) from exc
            # 没有完整的新正文时，只能从上次完整版本重新压缩。
            continue

        usage.add(response.token_usage)
        edits = revised
        text = candidate
        current = count_skill_tokens(text)
        (folder / f"压缩后技能_{suffix}.md").write_text(text, encoding="utf-8")
        accepted = current <= SKILL_MAX_TOKENS
        record.update(
            after_tokens=current,
            status="completed" if accepted else "over_limit",
            token_usage=asdict(response.token_usage),
        )
        _save(path, record)
        if accepted:
            return ReflectionResult(text, usage, edits)

    raise ModelError(
        f"第 {version} 版 Skill 经原客户端模型压缩 {len(COMPRESSION_TARGETS)} 次后"
        f"仍未取得完整合规正文，最近完整版本为 {current} token，详见 {path.name}",
        usage,
    )
