"""不访问网络。真实提示词配合预设网关响应，所有归档写入临时目录。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.client.assessment.runner import TokenUsage
from src.client.training.runner import ModelResponse
from src.server.aggregation import ServerAggregator, rewrite_skill
from src.server.server import PatchSubmission, RoundState, SegmentState, Server


PROMPTS = Path(__file__).resolve().parents[2] / "prompts" / "server"
OLD = "# SQL\n\n## 连接\n先检查列名。\n"
ADD = '{"op":"add","target":"连接","text":"先核对主外键。"}'
SIMILAR = '{"op":"add","target":"连接","text":"确认主键和外键关系。"}'
REPLACE = '{"op":"replace","target":"先检查列名。","text":"先核对表名和列名。"}'
DELETE = '{"op":"delete","target":"先检查列名。"}'
INSERT = '{"op":"insert","target":"先检查列名。","text":"确认表名。"}'
NEW = "# SQL\n\n## 连接\n先核对表名和列名。\n先核对主外键。"


class FakeGateway:
    def __init__(self):
        self.calls = []
        self.replies = []

    def chat(self, model_config, messages, max_tokens):
        self.calls.append((model_config, messages, max_tokens))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return ModelResponse(reply, TokenUsage(12, 2, 8, 1))
        return reply


@pytest.fixture
def run(tmp_path):
    server = Server(
        server_model={"model": "test"},
        server_prompt=PROMPTS / "aggregate.md",
        rewrite_prompt=PROMPTS / "rewrite.md",
        Server_history_skills=tmp_path / "skills",
        current_skill=OLD,
        current_segment=SegmentState(1, winners=["a", "b", "c"]),
    )
    # 测试用长度函数便于构造恰好达到、刚超出上限的输入。
    return ServerAggregator(server, FakeGateway(), len, merged_dir=tmp_path / "merged")


def packets(a="", b="", c="", k=1):
    return [
        PatchSubmission("c", k, c, 3),
        PatchSubmission("a", k, a, 1),
        PatchSubmission("b", k, b, 2),
    ]


def test_two_calls_and_archive(run, tmp_path):
    gateway = run.model_gateway
    gateway.replies = [REPLACE + "\n" + ADD, NEW]
    # 模型假定选择靠前的同义建议，并选择替换而非删除，故意倒序返回。
    batch = packets(ADD + '\n{"op":', SIMILAR + "\n" + DELETE, REPLACE, k=6)
    run.server.current_segment = SegmentState(2, winners=["a", "b", "c"])
    result = run.aggregate(6, OLD, batch)
    assert result.success, result.error
    assert result.skill_version == 6
    assert result.merged_patch == ADD + "\n" + REPLACE
    assert result.new_skill == NEW
    assert result.skill_token_count == len(NEW)
    assert result.token_usage == TokenUsage(24, 4, 16, 2)
    assert len(result.skipped) == 1
    assert len(gateway.calls) == 2
    (_, first, _), (_, second, limit) = gateway.calls
    assert all(call[0] is run.server.server_model for call in gateway.calls)
    assert (
        first[0]["content"]
        == run.server.server_prompt.read_text(encoding="utf-8").strip()
    )
    assert (
        second[0]["content"]
        == run.server.rewrite_prompt.read_text(encoding="utf-8").strip()
    )
    assert json.loads(first[1]["content"]) == {
        "round_id": 6,
        "current_skill": OLD,
        "patches": [json.loads(x) for x in (ADD, SIMILAR, DELETE, REPLACE)],
    }
    assert limit == 2000
    assert json.loads(second[1]["content"]) == {
        "current_skill": OLD,
        "merged_patch": [json.loads(ADD), json.loads(REPLACE)],
        "server_max_token": limit,
    }
    assert (tmp_path / "merged/round_6.jsonl").read_text(
        encoding="utf-8"
    ) == result.merged_patch
    assert (tmp_path / "skills/v6.md").read_text(encoding="utf-8") == NEW
    state = run.server.round_history[6]
    assert state is run.server.current_round
    assert [p.client_id for p in state.received_patches] == ["a", "b", "c"]
    assert state.skill_token_count == run.server.skill_token_count == len(NEW)
    assert state.merged_patch == result.merged_patch
    assert not state.is_segment_end
    assert run.server.current_skill == NEW


def test_invalid_sources_and_duplicate_submissions_do_not_fill_missing_slot(run):
    batch = packets()[:-1] + [
        PatchSubmission("a", 1, ADD, 4),
        PatchSubmission("b", 2, ADD, 5),
        PatchSubmission("x", 1, ADD, 6),
    ]
    result = run.aggregate(1, OLD, batch)
    assert not result.success and "缺少 b" in result.error
    assert len(result.skipped) == 3
    assert not run.model_gateway.calls
    assert not run.server.round_history
    # 首次空包也有效，同一客户端后来上传的补丁不替换它。
    result = run.aggregate(1, OLD, batch + [PatchSubmission("b", 1, "", 7)])
    assert result.success and result.new_skill == OLD
    assert not run.model_gateway.calls


def test_only_valid_complete_lines_and_earliest_duplicate_survive(run):
    bad = [
        "not json",
        "{}",
        "[]",
        '{"op":[]}',
        '{"op":"other","target":"x"}',
        '{"op":"delete","target":"缺失"}',
        '{"op":"add","target":"连接"}',
        '{"op":"delete","target":"先检查列名。","text":"不能删除"}',
    ]
    duplicate = '{"text":"先核对主外键。", "op":"add", "target":"连接"}'
    batch = packets("\n".join(bad), INSERT + "\n" + ADD, duplicate + "\n" + "x" * 300)
    run.model_gateway.replies = [INSERT + "\n" + ADD + "\n" + ADD]
    result = run.aggregate_patches(OLD, batch, 1)
    assert result.success and result.merged_patch == INSERT + "\n" + ADD
    assert len(result.skipped) == len(bad) + 2
    assert len(json.loads(run.model_gateway.calls[0][1][1]["content"])["patches"]) == 2
    assert run.server.current_skill == OLD and not run.server.round_history


def test_merged_patch_is_not_limited_to_one_client_budget(run):
    a = ADD.replace("先核对主外键。", "甲" * 200)
    b = ADD.replace("先核对主外键。", "乙" * 200)
    run.model_gateway.replies = [a + "\n" + b, NEW]
    result = run.aggregate(1, OLD, packets(a, b))
    assert result.success and len(result.merged_patch) > 300
    assert run.model_gateway.calls[0][2] >= len(result.merged_patch)


@pytest.mark.parametrize("patches", [packets(), packets("bad", '{"op":', "{}")])
def test_no_candidates_still_archives_original_without_calls(run, tmp_path, patches):
    result = run.aggregate(1, OLD, patches)
    assert result.success and result.new_skill == OLD
    assert result.skill_token_count == len(OLD)
    assert not run.model_gateway.calls
    assert (tmp_path / "merged/round_1.jsonl").read_bytes() == b""
    assert (tmp_path / "skills/v1.md").read_bytes() == OLD.encode()


def test_explicit_no_selection_skips_rewrite_and_marks_segment_end(run):
    run.model_gateway.replies = ["[]"]
    result = run.aggregate(5, OLD, packets(ADD, k=5))
    assert result.success and result.skill_version == 5
    assert result.new_skill == OLD and result.merged_patch == ""
    assert result.token_usage.call_count == len(run.model_gateway.calls) == 1
    assert run.server.current_round.is_segment_end


@pytest.mark.parametrize(
    "replies,expected_calls",
    [
        ([RuntimeError("模型不可用")], 1),
        ([""], 1),
        ([ADD + '\n{"op":'], 1),
        ([SIMILAR], 1),
        ([DELETE + "\n" + REPLACE], 1),
        ([ADD, RuntimeError("改写失败")], 2),
        ([ADD, ""], 2),
        ([ADD, ADD], 2),
        ([ADD, "[" + ADD + "]"], 2),
        ([ADD, "超" * 2001], 2),
        (
            [
                ADD,
                SimpleNamespace(
                    content="半截", finish_reason="length", token_usage=TokenUsage()
                ),
            ],
            2,
        ),
    ],
)
def test_rejected_outputs_never_publish(run, tmp_path, replies, expected_calls):
    run.model_gateway.replies = list(replies)
    result = run.aggregate(1, OLD, packets(ADD, DELETE, REPLACE))
    assert not result.success and result.error
    assert len(run.model_gateway.calls) == expected_calls
    assert result.skill_version is None
    assert not list(tmp_path.iterdir())
    assert run.server.current_skill == OLD
    assert not run.server.round_history


def test_exact_limit_and_standalone_rewrite(run):
    run.server.server_max_token = len(NEW)
    run.model_gateway.replies = [NEW]
    result = rewrite_skill(
        OLD, ADD, server=run.server, model_gateway=run.model_gateway, token_counter=len
    )
    assert result.success and result.skill_token_count == len(NEW)
    assert run.model_gateway.calls[0][2] == len(NEW)
    assert not run.server.round_history


def test_duplicate_round_or_wrong_segment_rejected_before_model_call(run, tmp_path):
    assert run.aggregate(1, OLD, packets()).success
    assert not run.aggregate(1, OLD, packets(ADD)).success
    assert not run.aggregate(6, OLD, packets(ADD, k=6)).success
    assert not run.aggregate(2, "错误的旧版", packets(ADD, k=2)).success
    assert (tmp_path / "skills/v1.md").read_bytes() == OLD.encode()
    assert not run.model_gateway.calls


def test_second_write_failure_rolls_back_patch_and_keeps_state(run, tmp_path):
    (tmp_path / "skills").write_text("占位", encoding="utf-8")
    result = run.aggregate(1, OLD, packets())
    assert not result.success
    assert not (tmp_path / "merged/round_1.jsonl").exists()
    assert (tmp_path / "skills").read_text(encoding="utf-8") == "占位"
    assert not run.server.round_history and run.server.current_round is None


def test_windows_initial_skill_and_consecutive_rounds(run, tmp_path):
    history = tmp_path / "skills"
    history.mkdir()
    (history / "v0.md").write_bytes(OLD.replace("\n", "\r\n").encode("utf-8-sig"))
    run.model_gateway.replies = [ADD, NEW]
    first = run.aggregate(1, OLD, packets(ADD))
    assert first.success, first.error
    assert not run.aggregate(3, NEW, packets(ADD, k=3)).success
    assert not run.aggregate(2, OLD, packets(ADD, k=2)).success
    second = run.aggregate(2, NEW, packets(k=2))
    assert second.success and second.skill_version == 2
    assert (history / "v1.md").read_bytes() == (history / "v2.md").read_bytes()
    assert run.server.round_history[1].merged_patch == ADD
    assert not run.server.round_history[2].merged_patch
    assert len(run.model_gateway.calls) == 2


def test_pending_round_and_existing_archive_guard(run, tmp_path):
    run.server.current_round = RoundState(round_id=2)
    assert not run.aggregate(1, OLD, packets(ADD)).success
    run.server.current_round = None
    path = tmp_path / "skills/v1.md"
    path.parent.mkdir()
    path.write_text("已有正文", encoding="utf-8")
    assert not run.aggregate(1, OLD, packets(ADD)).success
    assert path.read_text(encoding="utf-8") == "已有正文"
    assert not run.model_gateway.calls


def test_complete_line_at_limit_is_kept_before_truncated_suffix(run):
    line = ADD.replace("先核对主外键。", "先核对主外键。" + "甲" * (300 - len(ADD)))
    assert len(line) == 300
    run.model_gateway.replies = [line]
    result = run.aggregate_patches(OLD, packets(line + '\n{"op":'), 1)
    assert result.success and result.merged_patch == line
    assert len(result.skipped) == 1


def test_segment_boundary_and_one_winner_follow_configuration(run, tmp_path):
    run.rounds_per_segment = 2
    run.server.current_segment = SegmentState(1, winners=["a"])
    assert run.aggregate(1, OLD, [PatchSubmission("a", 1, "", 1)]).success
    assert run.aggregate(2, OLD, [PatchSubmission("a", 2, "", 1)]).success
    assert run.server.current_round.is_segment_end
    run.server.current_segment = SegmentState(2, winners=["b"])
    assert run.aggregate(3, OLD, [PatchSubmission("b", 3, "", 1)]).success
    assert not run.server.current_round.is_segment_end
    assert (tmp_path / "skills/v3.md").read_bytes() == OLD.encode()
