"""单个参训端的本地状态。服务器只接收补丁，不接收逐题轨迹。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.client.assessment.runner import TokenUsage
from src.client.client import Client
from src.client.reflection.engine import ReflectionEngine
from src.client.reflection.patches import LocalPatch, PatchManager, records_for
from src.client.training.runner import LocalTrainer, RoundTrainingResult
from src.server.server import PatchSubmission


@dataclass
class LocalRound:
    training: RoundTrainingResult
    usage: TokenUsage = field(default_factory=TokenUsage)
    warnings: list[str] = field(default_factory=list)
    compressed: bool = False
    deferred_verification: bool = False
    deferred_patch: bool = False


class ClientAgent:
    def __init__(
        self,
        client: Client,
        trainer: LocalTrainer,
        reflection: ReflectionEngine,
        patches: PatchManager,
    ):
        self.client = client
        self.trainer = trainer
        self.reflection = reflection
        self.patches = patches
        self.pending: LocalRound | None = None
        self.first_round: int | None = None
        self.last_round: int | None = None
        self.deferred: (
            tuple[RoundTrainingResult, RoundTrainingResult, str, str] | None
        ) = None

    def begin_segment(self, rounds: int, *, won: bool) -> None:
        """仅段首允许参训轮号跳跃。隔段重返时丢弃旧版验证材料。"""
        c = self.client
        if c.is_final or self.pending is not None or c.segment_id < 1 or rounds < 1:
            raise ValueError("客户端尚未完成上轮或段参数无效")
        first = (c.segment_id - 1) * rounds + 1
        if c.client_skill is None or c.client_skill.name != f"v{first - 1}.md":
            raise ValueError("段首未同步最新 Skill")
        if c.round_id >= first:
            raise ValueError("不能重复启动已参训的段")
        c.local_round = 0
        c.verify_patch = ""
        if not won or c.round_id != first - 1:
            self.deferred = None
        self.first_round = first if won else None
        self.last_round = first + rounds - 1 if won else None

    def prepare(self, round_id: int, size: int) -> str:
        c = self.client
        if c.is_final:
            raise ValueError("客户端已收到任务结束通知")
        if self.pending is not None:
            raise ValueError(f"{c.client_id} 上一轮尚未完成")
        if c.segment_id:
            if (
                self.first_round is None
                or round_id != self.first_round + c.local_round
                or round_id > self.last_round
                or size != c.data_size
            ):
                raise ValueError("未中标、段内轮次不连续或题量与申报不符")
        if round_id != self.first_round and c.round_id != round_id - 1:
            raise ValueError(f"{c.client_id} 上一轮尚未完成或轮次不连续")
        delayed = LocalPatch()
        deferred_verification = self.deferred is not None
        if self.deferred is not None:
            if self.deferred[0].round_id != round_id - 1:
                raise ValueError("跨段验证材料与当前版本不符")
            delayed = self.patches.verify(c, *self.deferred, has_next_round=True)
            c.verify_patch = delayed.text
            self.deferred = None
        c.local_round = round_id - (self.first_round or 1) + 1
        train = self.trainer.train_round(c.client_id, round_id, size)
        skill = c.client_skill.read_text(encoding="utf-8")
        if train.skill_version != round_id - 1:
            raise ValueError("训练版本错误")
        reflected = self.reflection.reflect(
            c.client_id,
            round_id,
            records_for(train),
            skill,
            train.skill_version,
            c.reflect_times or 1,
        )
        c.train_patch = reflected.train_patch
        upload = self.patches.pack(c, skill)
        c.upload_patch = upload.text
        self.pending = LocalRound(
            train,
            compressed=upload.compressed,
            deferred_verification=deferred_verification,
            deferred_patch=bool(delayed.text),
        )
        self.pending.warnings.extend(delayed.warnings)
        for usage in (
            delayed.usage,
            train.token_usage,
            reflected.token_usage,
            upload.usage,
        ):
            self.pending.usage.add(usage)
        if not reflected.success:
            self.pending.warnings.append(reflected.error)
        self.pending.warnings.extend(upload.warnings)
        return c.upload_patch

    def acknowledge(self, submission: PatchSubmission) -> None:
        c = self.client
        if (submission.client_id, submission.round_id, submission.patch) != (
            c.client_id,
            c.round_id,
            c.upload_patch,
        ):
            raise ValueError("上传回执与实际提交不一致")
        record = {
            **asdict(submission),
            "skill_version": c.round_id - 1,
            "train_patch": c.train_patch,
            "verify_patch": c.verify_patch,
            "compressed": self.pending.compressed,
            "upload_tokens": self.patches.counter(c.upload_patch),
        }
        c.history_patch.parent.mkdir(parents=True, exist_ok=True)
        with c.history_patch.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        c.verify_patch = ""

    def retest(self, new_path: Path, has_next_round: bool) -> dict:
        c = self.client
        local = self.pending
        if local is None or new_path.name != f"v{c.round_id}.md":
            raise ValueError(f"{c.client_id} 没有对应的训练批次或下发版本不符")
        old_skill = c.client_skill.read_text(encoding="utf-8")
        c.client_skill = new_path
        new_skill = new_path.read_text(encoding="utf-8")
        train = local.training
        retest = self.trainer.retest_round(c.client_id, train, new_skill, c.round_id)
        at_end = c.round_id == self.last_round
        has_next_round = has_next_round and not at_end
        if at_end and retest.correct_count < train.correct_count:
            self.deferred = (train, retest, old_skill, new_skill)
        verify = self.patches.verify(
            c, train, retest, old_skill, new_skill, has_next_round
        )
        c.verify_patch = verify.text
        local.usage.add(retest.token_usage)
        local.usage.add(verify.usage)
        local.warnings.extend(verify.warnings)
        summary = {
            "client_id": c.client_id,
            "segment_id": c.segment_id,
            "local_round": c.local_round,
            "verification_deferred": self.deferred is not None,
            "previous_segment_verified": local.deferred_verification,
            "previous_segment_patch": local.deferred_patch,
            "round_id": c.round_id,
            "question_ids": train.question_ids,
            "train_version": train.skill_version,
            "retest_version": retest.skill_version,
            "train_correct": train.correct_count,
            "retest_correct": retest.correct_count,
            "train_accuracy": train.correct_count / len(train.questions),
            "retest_accuracy": retest.correct_count / len(retest.questions),
            "verify_triggered": has_next_round
            and retest.correct_count < train.correct_count,
            "next_verify_patch": c.verify_patch,
            "question_errors": sum(
                bool(q.error_type) for q in train.questions + retest.questions
            ),
            "token_usage": asdict(local.usage),
            "warnings": local.warnings,
        }
        self.pending = None
        return summary
