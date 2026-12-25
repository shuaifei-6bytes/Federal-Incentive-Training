"""客户端的数据结构。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Client:
    # 固定信息
    client_id: str
    client_model: dict[str, Any]
    train_data_path: Path
    work_prompt: Path
    reflect_prompt: Path
    verify_prompt: Path
    compress_prompt: Path

    # 成本与能力
    cost_params: dict[str, Any]
    initial_size: int = 0
    exec_score: float | None = None
    reflect_score: float | None = None

    # 当前状态
    segment_id: int = 0
    local_round: int = 0
    round_id: int = 0
    data_size: int = 0
    question_ids: list[int] = field(default_factory=list)
    train_patch: str = ""
    verify_patch: str = ""
    upload_patch: str = ""
    work_steps: int | None = None
    reflect_times: int | None = None
    reflect_max_token: int | None = None
    verify_patch_max_token: int = 200
    patch_max_token: int = 300

    # 存档信息
    client_skill: Path | None = None
    history_skill: Path | None = None
    history_patch: Path | None = None
    question_record: Path | None = None
    settlements: list[dict[str, Any]] = field(default_factory=list)
    # 同步段号和本端完成选档是两个独立事件。
    selected_segment_id: int = 0
    is_final: bool = False
