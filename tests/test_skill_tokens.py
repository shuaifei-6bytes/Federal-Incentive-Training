"""用真实词表、内存模型和临时目录复核 Skill 计量，不访问模型服务。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import 数据量敏感性实验 as experiment
from src.client.assessment import compression
from src.client.assessment.runner import (
    AssessmentRunner, QuestionResult, ReflectionResult, TokenUsage,
)
from src.client.training.runner import ModelResponse
from src.common.model_client import build_token_counter
from src.common.skill_tokens import (
    SKILL_TOKEN_BASIS, count_skill_tokens, normalize_skill, skill_token_record,
)
from src.federated import ROOT, prepare_task, read_config


TEXT = "# SQL 解题规则\n\n1. 使用 COUNT(*)。\n2. <|endoftext|>"


def test_reference_count_and_file_normalization():
    windows = "\ufeff\r\n" + TEXT.replace("\n", "\r\n") + " \r\n"
    assert normalize_skill(windows) == TEXT
    assert count_skill_tokens(windows) == count_skill_tokens(TEXT) == 21
    assert count_skill_tokens("\ufeff\r\n \t") == 0
    assert build_token_counter() is compression.count_skill_tokens is count_skill_tokens
    with pytest.raises(ValueError, match="token_encoding"):
        build_token_counter("cl100k_base")


@pytest.mark.parametrize("output", [0, 2, 1500, 3200])
def test_body_independent_of_provider_usage(output):
    usage = TokenUsage(output_tokens=output)
    revised = experiment.check_revision(TEXT, usage, "", [])
    assert revised["skill_tokens"] == 21
    assert revised["reflection_output_tokens"] == output
    kept = experiment.check_revision(" KEEP\r\n", usage, TEXT, [])
    assert kept["skill_tokens"] == 21 and kept["skill"] == TEXT and not kept["changed"]
    assert experiment.check_revision("KEEP", usage, "", [])["skill_tokens"] == 0


@pytest.mark.parametrize("length", [1999, 2000, 2001])
def test_limit_uses_full_text_and_logs_rejection(tmp_path, length):
    text = "a" + " a" * (length - 1)
    assert count_skill_tokens(text) == length
    usage = TokenUsage(input_tokens=15, output_tokens=1500, call_count=1)
    gateway = Mock()
    gateway.chat.return_value = ModelResponse(text, usage)
    plan = SimpleNamespace(questions={}, models={"c": {"model": "offline"}})
    path = tmp_path / "reflection.json"
    result = experiment.reflect(plan, gateway, "c", path, "", [])
    assert result["completed"] and result["skill_tokens"] == length
    assert result["skill_token_basis"] == SKILL_TOKEN_BASIS
    assert result["skill_over_limit"] == (length > 2000)
    if length > 2000:
        with pytest.raises(ValueError, match="计量口径"):
            experiment.verify_skill(result, result["skill"], path)
        experiment.verify_skill(result, result["skill"], path, allow_over_limit=True)
    else:
        experiment.verify_skill(result, result["skill"], path)
        # 缓存命中也必须复算，不能只比较请求签名。
        experiment.save(path, {**result, "skill_tokens": usage.output_tokens})
        with pytest.raises(ValueError, match="计量口径"):
            experiment.reflect(plan, gateway, "c", path, "", [])
    gateway.chat.assert_called_once()
    assert experiment.usage_summary([result])["output_tokens"] == 1500


def test_final_compression_preserves_raw_and_updates_summary(tmp_path):
    class Plan:
        def __init__(self, folder):
            self.folder = folder
            self.models = {"c": {"model": "offline"}}

        def arm(self, cid, size):
            return self.folder / "train" / cid / f"d{size:02}"

    plan = Plan(tmp_path)
    folder = plan.arm("c", 5)
    folder.mkdir(parents=True)
    raw = "a" + " a" * 2000
    assert count_skill_tokens(raw) == 2001
    (folder / "v5.md").write_text(raw, encoding="utf-8")
    experiment.save(folder / "summary.json", {"client": "c", "size": 5})
    gateway = Mock()
    gateway.chat.return_value = ModelResponse(
        "# 压缩后的规则", TokenUsage(input_tokens=10, output_tokens=5, call_count=1)
    )

    assert experiment.compress_arm(plan, gateway, "c", 5)
    assert (folder / "v5_压缩前.md").read_text(encoding="utf-8") == raw
    assert (folder / "v5.md").read_text(encoding="utf-8") == "# 压缩后的规则"
    summary = experiment.read_json(folder / "summary.json")
    assert summary["skill_tokens"] == count_skill_tokens("# 压缩后的规则")
    assert summary["compression"]["raw_skill_tokens"] == 2001
    assert not summary["skill_over_limit"]
    assert experiment.read_json(folder / "compression.json")["completed"]
    gateway.chat.assert_called_once()


def test_before_evaluation_rejects_legacy_count_and_changed_text():
    row = {**skill_token_record(TEXT), "skill_sha256": experiment.digest(TEXT)}
    experiment.verify_skill(row, TEXT, "example")
    with pytest.raises(ValueError):
        experiment.verify_skill({**row, "skill_token_basis": "model_output"}, TEXT, "example")
    with pytest.raises(ValueError):
        experiment.verify_skill(row, TEXT + " other", "example")


def test_assessment_separates_usage_from_length(tmp_path):
    client = SimpleNamespace(client_id="c", question_record=tmp_path)
    reply = ReflectionResult(TEXT, TokenUsage(output_tokens=2500))
    runner = AssessmentRunner(None, lambda *args: reply)
    runner._reflect_once(client, [QuestionResult("q")], "", 5, 1, float("inf"))
    logged = experiment.read_json(tmp_path / "reflection_1.json")
    assert logged["skill_tokens"] == 21 and not logged["skill_over_limit"]
    assert logged["token_usage"]["output_tokens"] == 2500


def test_initial_skill_uses_same_meter(tmp_path):
    config = read_config(ROOT / "configs/basic.yaml")
    initial = tmp_path / "initial.md"
    initial.write_bytes(("\ufeff" + TEXT + "\r\n").encode())
    config.update(initial_skill=str(initial))
    output = tmp_path / "training"
    with pytest.raises(ValueError, match="超过上限"):
        prepare_task({**config, "skill_max_tokens": 20}, output, simulation=True)
    _, server, _ = prepare_task(config, output, simulation=True)
    assert server.skill_token_count == count_skill_tokens(TEXT) == 21
    assert not output.exists()
