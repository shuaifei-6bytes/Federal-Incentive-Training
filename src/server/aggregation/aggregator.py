"""按全局轮次收齐参训客户端的补丁，合并后改写并归档 Skill。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from src.client.assessment.runner import TokenUsage
from src.server.server import PatchSubmission, RoundState, Server

from ._model import ServerModelGateway, TokenCounter, call_model
from .rewriter import rewrite_skill


PATCH_MAX_TOKENS = 300


@dataclass
class PatchResult:
    merged_patch: str = ""
    received_patches: list[PatchSubmission] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    success: bool = False
    error: str = ""


@dataclass
class AggregationResult:
    merged_patch: str = ""
    new_skill: str = ""
    skill_version: int | None = None
    skill_token_count: int = 0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    skipped: list[str] = field(default_factory=list)
    success: bool = False
    error: str = ""


def _parse_edit(line: str, current_skill: str) -> dict[str, str]:
    """保留操作的语义字段，统一字段顺序，以便按内容去重。"""
    item = json.loads(line)
    if not isinstance(item, dict):
        raise ValueError("建议必须是 JSON 对象")
    op, target = item.get("op"), item.get("target")
    if op not in ("add", "insert", "replace", "delete"):
        raise ValueError("不支持的 op")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("缺少 target")
    if op != "add" and target not in current_skill:
        raise ValueError("target 在上一版 Skill 中不存在")
    edit = {"op": op, "target": target}
    text = item.get("text")
    if op == "delete":
        if text not in (None, ""):
            raise ValueError("delete 不应包含 text")
    elif not isinstance(text, str) or not text.strip():
        raise ValueError("缺少 text")
    else:
        edit["text"] = text
    return edit


def _key(edit: dict[str, str]) -> str:
    return json.dumps(edit, ensure_ascii=False, separators=(",", ":"))


def _check_selection(
    content: str, candidates: dict[str, dict[str, str]], current_skill: str
) -> str:
    """只允许模型从原建议中选择，按服务器接收顺序恢复 JSONL。"""
    if content == "[]":
        return ""
    selected = set()
    changes = set()
    for line in content.splitlines():
        if not line.strip():
            continue
        edit = _parse_edit(line, current_skill)
        key = _key(edit)
        if key not in candidates:
            raise ValueError("聚合模型返回了未提交的建议")
        if key in selected:
            continue
        if edit["op"] in ("replace", "delete"):
            if edit["target"] in changes:
                raise ValueError("同一原文仍有互斥的删除或替换操作")
            changes.add(edit["target"])
        selected.add(key)
    return "\n".join(key for key in candidates if key in selected)


class ServerAggregator:
    def __init__(
        self,
        server: Server,
        model_gateway: ServerModelGateway,
        token_counter: TokenCounter,
        *,
        merged_dir: Path = Path("records/patches/merged"),
        rounds_per_segment: int = 5,
        participants: Sequence[str] | None = None,
    ):
        if rounds_per_segment < 1 or server.server_max_token < 1:
            raise ValueError("每段轮数和 Skill 长度上限必须大于 0")
        self.server = server
        self.model_gateway = model_gateway
        self.token_counter = token_counter
        self.merged_dir = Path(merged_dir)
        self.rounds_per_segment = rounds_per_segment
        self.participants = None if participants is None else tuple(participants)
        if participants is not None and (
            not participants or len(set(participants)) != len(participants)
        ):
            raise ValueError("固定参训名单不能为空或重复")

    def _collect(
        self, round_id: int, submissions: Sequence[PatchSubmission], result: PatchResult
    ) -> None:
        participants = self.participants
        if participants is None:
            segment = self.server.current_segment
            if not segment or not segment.winners:
                raise ValueError("缺少本段中标名单")
            if (round_id - 1) // self.rounds_per_segment + 1 != segment.segment_id:
                raise ValueError("全局轮号与当前段号不符")
            participants = segment.winners
        missing = set(participants)
        for packet in sorted(submissions, key=lambda p: p.received_order):
            if packet.round_id != round_id:
                result.skipped.append(f"{packet.client_id} 轮号不符")
            elif packet.client_id not in participants:
                result.skipped.append(f"{packet.client_id} 未参训")
            elif packet.client_id not in missing:
                result.skipped.append(f"{packet.client_id} 重复提交")
            else:
                # 空包也是一次提交，后续同端重发不能替换已收到的内容。
                result.received_patches.append(packet)
                missing.remove(packet.client_id)
        if missing:
            raise ValueError(f"尚未收齐补丁，缺少 {', '.join(sorted(missing))}")

    def _candidates(
        self, current_skill: str, result: PatchResult
    ) -> dict[str, dict[str, str]]:
        candidates = {}
        for packet in result.received_patches:
            over_limit = self.token_counter(packet.patch) > PATCH_MAX_TOKENS
            prefix = ""
            for number, line in enumerate(packet.patch.splitlines(keepends=True), 1):
                label = f"{packet.client_id} 第 {number} 行"
                if over_limit:
                    # 截断时只取完整的建议，行尾分隔符不影响上一条是否完整。
                    if (
                        self.token_counter(prefix + line.rstrip("\r\n"))
                        > PATCH_MAX_TOKENS
                    ):
                        result.skipped.append(f"{label} 起超出单端补丁上限")
                        break
                    prefix += line
                if not line.strip():
                    continue
                try:
                    edit = _parse_edit(line, current_skill)
                except ValueError as exc:
                    result.skipped.append(f"{label} 无效，{exc}")
                    continue
                key = _key(edit)
                if key in candidates:
                    result.skipped.append(f"{label} 重复建议")
                else:
                    candidates[key] = edit
        return candidates

    def aggregate_patches(
        self,
        current_skill: str,
        received_patches: Sequence[PatchSubmission],
        round_id: int,
    ) -> PatchResult:
        """第一步只合并补丁，不更新全局 Skill 或写入磁盘。"""
        result = PatchResult()
        try:
            self._collect(round_id, received_patches, result)
            candidates = self._candidates(current_skill, result)
            if candidates:
                # 300 token 仅限制单端上传，合并时为每个参训端分配生成空间。
                content = call_model(
                    self.model_gateway,
                    self.server.server_model,
                    self.server.server_prompt,
                    {
                        "round_id": round_id,
                        "current_skill": current_skill,
                        "patches": list(candidates.values()),
                    },
                    PATCH_MAX_TOKENS * (len(result.received_patches) + 1),
                    result.token_usage,
                )
                result.merged_patch = _check_selection(
                    content, candidates, current_skill
                )
            result.success = True
        except Exception as exc:
            result.error = f"补丁聚合失败，{type(exc).__name__}: {exc}"
        return result

    def aggregate(
        self,
        round_id: int,
        current_skill: str,
        received_patches: Sequence[PatchSubmission],
    ) -> AggregationResult:
        """对外入口。两步均成功并完成存档后，才发布本轮版本。"""
        result = AggregationResult()
        server = self.server
        skill_dir = Path(server.Server_history_skills)
        skill_path = skill_dir / f"v{round_id}.md"
        patch_path = self.merged_dir / f"round_{round_id}.jsonl"
        try:
            if round_id < 1 or server.is_final:
                raise ValueError("全局轮号无效或训练已结束")
            if (
                round_id in server.round_history
                or skill_path.exists()
                or patch_path.exists()
            ):
                raise FileExistsError(f"第 {round_id} 轮已有存档，禁止覆盖")
            if server.round_history and round_id != max(server.round_history) + 1:
                raise ValueError("本轮未衔接上一轮存档")
            active = server.current_round
            if (
                active
                and active.round_id != round_id
                and not (active.round_id == active.skill_version == round_id - 1)
            ):
                raise ValueError("提交轮号与服务器当前轮次不符")
            if server.current_skill and _normalize(current_skill) != _normalize(
                server.current_skill
            ):
                raise ValueError("传入的 Skill 与服务器当前正文不符")
            previous = skill_dir / f"v{round_id - 1}.md"
            if previous.is_file() and previous.read_text(
                encoding="utf-8-sig"
            ) != _normalize(current_skill):
                raise ValueError(f"传入的 Skill 与 {previous.name} 不符")

            patch = self.aggregate_patches(current_skill, received_patches, round_id)
            result.token_usage.add(patch.token_usage)
            result.skipped = patch.skipped
            if not patch.success:
                result.error = patch.error
                return result
            result.merged_patch = patch.merged_patch
            rewrite = rewrite_skill(
                current_skill,
                patch.merged_patch,
                server=server,
                model_gateway=self.model_gateway,
                token_counter=self.token_counter,
            )
            result.token_usage.add(rewrite.token_usage)
            if not rewrite.success:
                result.error = rewrite.error
                return result

            state = RoundState(
                round_id=round_id,
                received_patches=patch.received_patches,
                merged_patch=patch.merged_patch,
                skill_version=round_id,
                skill_token_count=rewrite.skill_token_count,
                is_segment_end=self.participants is None
                and round_id % self.rounds_per_segment == 0,
            )
            _archive(patch_path, patch.merged_patch, skill_path, rewrite.new_skill)
            server.current_skill = rewrite.new_skill
            server.skill_token_count = rewrite.skill_token_count
            server.current_round = state
            server.round_history[round_id] = state
            result.new_skill = rewrite.new_skill
            result.skill_version = round_id
            result.skill_token_count = rewrite.skill_token_count
            result.success = True
        except Exception as exc:
            result.error = f"第 {round_id} 轮聚合失败，{type(exc).__name__}: {exc}"
        return result


def _normalize(text: str) -> str:
    """仅比较版本时兼容 Windows 文件的 BOM 和换行符。"""
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _archive(patch_path: Path, patch: str, skill_path: Path, skill: str) -> None:
    """排他创建两个文件。失败时只撤回本次新建的文件。"""
    created = []
    try:
        for path, text in ((patch_path, patch), (skill_path, skill)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="") as handle:
                created.append(path)
                handle.write(text)
    except (OSError, UnicodeError):
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
