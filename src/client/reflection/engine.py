"""模型根据一轮训练记录生成 Skill 补丁。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from src.client.assessment.runner import TokenUsage
from src.client.client import Client
from src.client.training.runner import ModelResponse
from src.common.skill_tokens import count_skill_tokens


ALLOWED_OPS = {"add", "insert", "replace", "delete"}


class ReflectionModelGateway(Protocol):
    def chat(
        self,
        client: Client,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> ModelResponse: ...


TrainingRecords = list[dict[str, Any]] | Path | str
TokenCounter = Callable[[str], int]


@dataclass
class PatchValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    token_count: int | None = None


@dataclass
class ReflectionResult:
    train_patch: str
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    attempts: int = 0
    model_attempts: int = 0
    model_retries: int = 0
    success: bool = False
    error: str = ""
    validation_errors: list[str] = field(default_factory=list)
    second_attempted: bool = False


def validate_patch(
    patch: str,
    skill_text: str,
    token_count: int | None,
    max_tokens: int = 300,
) -> PatchValidationResult:
    errors: list[str] = []
    text = patch.strip()
    if not text:
        return PatchValidationResult(valid=True, errors=[], token_count=0)
    if "```" in text:
        errors.append("补丁正文不能使用 Markdown 代码块")

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行 JSON 不完整或格式错误：{exc.msg}")
            continue
        if not isinstance(item, dict):
            errors.append(f"第 {line_number} 行必须是 JSON 对象")
            continue

        op = item.get("op")
        target = item.get("target")
        if not isinstance(op, str) or op not in ALLOWED_OPS:
            errors.append(
                f"第 {line_number} 行 op 必须是 add、insert、replace 或 delete，"
                f"当前为 {op!r}"
            )
            continue
        if not isinstance(target, str) or not target.strip():
            errors.append(f"第 {line_number} 行必须包含非空字符串 target")
            target = ""

        if op in {"add", "insert", "replace"}:
            text_value = item.get("text")
            if not isinstance(text_value, str) or not text_value.strip():
                errors.append(f"第 {line_number} 行 {op} 必须提供非空字符串 text")
        elif op == "delete" and item.get("text") not in (None, ""):
            errors.append(f"第 {line_number} 行 delete 不应提供 text")

        if op in {"insert", "replace", "delete"} and target:
            if target not in skill_text:
                errors.append(
                    f"第 {line_number} 行 target 在当前 Skill 中不存在：{target}"
                )

    if token_count is None:
        errors.append("无法获取补丁输出 token 数，不能检查 300 token 限制")
    elif token_count > max_tokens:
        errors.append(f"补丁正文为 {token_count} token，超过 {max_tokens} token 限制")

    return PatchValidationResult(
        valid=not errors,
        errors=errors,
        token_count=token_count,
    )


class ReflectionEngine:
    def __init__(
        self,
        clients: Mapping[str, Client],
        model_gateway: ReflectionModelGateway,
        max_retries: int = 1,
        token_counter: TokenCounter | None = None,
    ):
        if max_retries < 0:
            raise ValueError("max_retries 不能小于 0")
        self.clients = clients
        self.model_gateway = model_gateway
        self.max_retries = max_retries
        self.token_counter = token_counter if token_counter is not None else count_skill_tokens

    def reflect(
        self,
        client_id: str,
        round_id: int,
        training_records: TrainingRecords,
        skill_text: str,
        skill_version: int,
        reflect_times: int,
    ) -> ReflectionResult:
        if reflect_times < 1:
            raise ValueError("reflect_times 必须大于 0")
        client = self.clients[client_id]
        records = self._load_records(training_records)
        messages = self._build_messages(
            client, round_id, records, skill_text, skill_version
        )
        max_tokens = client.reflect_max_token or 1000
        total_usage = TokenUsage()
        result = ReflectionResult(train_patch="", token_usage=total_usage)
        last_error = ""
        first_patch = ""
        first_errors: list[str] = []

        for _ in range(reflect_times):
            result.attempts += 1
            try:
                response = self._chat_with_retry(client, messages, max_tokens, result)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue

            total_usage.add(response.token_usage)
            first_patch = response.content.strip()
            validation = self._validate(first_patch, skill_text, client)
            if validation.valid:
                result.train_patch = first_patch
                result.success = True
                result.error = ""
                return result

            first_errors = validation.errors
            break

        if not first_patch:
            result.error = last_error or "反思失败"
            return result

        result.second_attempted = True
        result.attempts += 1
        try:
            retry_messages = self._build_retry_messages(
                client,
                round_id,
                records,
                skill_text,
                skill_version,
                first_patch,
                first_errors,
            )
            response = self._chat_with_retry(client, retry_messages, max_tokens, result)
        except Exception as exc:
            result.error = f"二次反思调用失败：{type(exc).__name__}: {exc}"
            result.validation_errors = first_errors
            return result

        total_usage.add(response.token_usage)
        second_patch = response.content.strip()
        validation = self._validate(second_patch, skill_text, client)
        if validation.valid:
            result.train_patch = second_patch
            result.success = True
            result.error = ""
            return result

        result.train_patch = ""
        result.success = False
        result.error = "二次反思仍未通过格式检查，上传空补丁"
        result.validation_errors = validation.errors
        return result

    def _validate(
        self,
        patch: str,
        skill_text: str,
        client: Client,
    ) -> PatchValidationResult:
        return validate_patch(
            patch,
            skill_text,
            self.token_counter(patch),
            client.patch_max_token,
        )

    def _chat_with_retry(
        self,
        client: Client,
        messages: list[dict[str, str]],
        max_tokens: int,
        result: ReflectionResult,
    ) -> ModelResponse:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            result.model_attempts += 1
            try:
                return self.model_gateway.chat(client, messages, max_tokens)
            except Exception as exc:
                last_error = exc
                result.token_usage.add(
                    getattr(exc, "token_usage", TokenUsage(call_count=1))
                )
                if attempt < self.max_retries:
                    result.model_retries += 1
                    continue
                break
        if last_error is not None:
            raise last_error
        raise RuntimeError("模型调用失败")

    def _load_records(self, training_records: TrainingRecords) -> list[dict[str, Any]]:
        if isinstance(training_records, (str, Path)):
            directory = Path(training_records)
            paths = sorted(directory.glob("*.json"))
            if not paths:
                raise ValueError(f"训练记录目录没有 JSON {directory}")
            return [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if not training_records:
            raise ValueError("训练记录不能为空")
        return list(training_records)

    def _build_messages(
        self,
        client: Client,
        round_id: int,
        records: list[dict[str, Any]],
        skill_text: str,
        skill_version: int,
    ) -> list[dict[str, str]]:
        reflect_prompt = self._read_prompt(client.reflect_prompt, "反思")
        user_prompt = self._context_text(round_id, skill_text, skill_version, records)
        return [
            {"role": "system", "content": reflect_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _build_retry_messages(
        self,
        client: Client,
        round_id: int,
        records: list[dict[str, Any]],
        skill_text: str,
        skill_version: int,
        first_patch: str,
        errors: list[str],
    ) -> list[dict[str, str]]:
        retry_path = Path(client.reflect_prompt).with_name("reflect_retry.md")
        retry_prompt = self._read_prompt(retry_path, "二次反思")
        context = self._context_text(round_id, skill_text, skill_version, records)
        error_text = "\n".join(f"- {error}" for error in errors)
        user_prompt = (
            f"{context}\n\n上一轮补丁\n{first_patch}\n\n格式检查错误\n{error_text}"
        )
        return [
            {"role": "system", "content": retry_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _context_text(
        self,
        round_id: int,
        skill_text: str,
        skill_version: int,
        records: list[dict[str, Any]],
    ) -> str:
        records_text = json.dumps(records, ensure_ascii=False, indent=2)
        return (
            f"全局轮号\n{round_id}\n\n"
            f"当前 Skill 版本\n{skill_version}\n\n"
            f"当前 Skill\n{skill_text}\n\n"
            f"本轮训练记录\n{records_text}"
        )

    def _read_prompt(self, path: Path, label: str) -> str:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"缺少{label}提示词 {path}")
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"{label}提示词为空 {path}")
        return content
