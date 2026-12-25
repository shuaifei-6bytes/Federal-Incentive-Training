"""跨段集成测试。显式执行本文件时才进入训练循环，仅用临时题库和本地替身。"""

import json
from decimal import Decimal
from random import Random

import yaml

from src.client.training.runner import GradeResult, ModelResponse
from src.common.records import save_json
from src.federated import ROOT, read_config, run_training
from src.simulation import MockClientGateway, MockServerGateway


class ControlledClient(MockClientGateway):
    def chat(self, client, messages, max_tokens):
        if messages[0]["content"].startswith("# work_prompt"):
            # 第 5 轮三个中标端均退步。第 6 轮只有连任者应补做验证反思。
            decline = client.round_id == 5 and client.client_skill.name == "v5.md"
            return ModelResponse("SELECT 0" if decline else "SELECT 1")
        return super().chat(client, messages, max_tokens)


class ControlledGrader:
    def grade(self, question, model_answer, database_root):
        return GradeResult(model_answer == question["SQL"])


def test_two_segments_rotate_winners_and_defer_verification(tmp_path, monkeypatch):
    config = read_config(ROOT / "configs/incentive.yaml")
    spec = read_config(ROOT / config["clients"])["clients"]["client_1"]
    roster = {}
    scores = {}
    db = tmp_path / "db"
    db.mkdir()
    (db / "schema.sql").write_text("CREATE TABLE t(a INT);", encoding="utf-8")
    for cid in "abcd":
        path = tmp_path / f"{cid}.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for q in range(50):
                row = {
                    "question_id": q,
                    "db_id": "db",
                    "question": "one",
                    "SQL": "SELECT 1",
                }
                out.write(json.dumps(row) + "\n")
        roster[cid] = {**spec, "train_data_path": str(path)}
        scores[cid] = {"model": spec["model"], "exec_score": 0.5, "reflect_score": 0.5}
    roster_path, scores_path = tmp_path / "clients.yaml", tmp_path / "scores.json"
    roster_path.write_text(yaml.safe_dump({"clients": roster}), encoding="utf-8")
    save_json(
        scores_path, {"status": "simulated", "simulation": True, "clients": scores}
    )
    config.update(
        clients=str(roster_path),
        databases=str(tmp_path),
        scores_path=str(scores_path),
        total_budget="1000",
        cost_defaults=dict(
            extra_input_tokens=1000, cached_input_tokens=200, output_tokens=100
        ),
    )
    # 首段同题量同价，按 ID 选 abc。第二段 abc 各剩 25 题，d 仍有 50 题。
    monkeypatch.setattr(Random, "choice", lambda self, sizes: sizes[0])
    output = tmp_path / "run"
    summary = run_training(
        config,
        output,
        client_gateway=ControlledClient(),
        server_gateway=MockServerGateway(),
        grader=ControlledGrader(),
        token_counter=len,
        simulation=True,
    )
    assert summary["segments"] == 2 and summary["rounds"] == 10
    assert summary["stop_reason"] == "insufficient_data"
    assert summary["final_skill"] == "skills/v10.md"
    assert summary["totals"]["train_questions"] == 5 * (15 + 20)
    assert summary["totals"]["retest_questions"] == summary["totals"]["train_questions"]
    for step in summary["history"]:
        assert step["submissions"] == step["retest_acks"] == 3
        assert step["is_segment_end"] == (step["round_id"] in (5, 10))
    assert summary["history"][0]["data_sizes"] == {"a": 5, "b": 5, "c": 5}
    assert summary["history"][5]["data_sizes"] == {"a": 5, "b": 5, "d": 10}
    for cid in "abd":
        detail = json.loads(
            (output / f"client_history/{cid}/round_6.json").read_text(encoding="utf-8")
        )
        assert detail["previous_segment_verified"] == (cid in "ab")
        assert detail["train_version"] == 5 and detail["local_round"] == 1
        assert len(detail["question_ids"]) == (10 if cid == "d" else 5)
    assert not (output / "client_history/c/round_6.json").exists()
    assert not (output / "client_history/d/round_5.json").exists()
    ledger = [
        json.loads(
            (output / f"settlements/segment_{sid}.json").read_text(encoding="utf-8")
        )
        for sid in (1, 2)
    ]
    assert ledger[0]["clients"]["d"]["won"] is False
    assert ledger[1]["clients"]["d"]["won"] is True
    assert ledger[1]["clients"]["c"]["net_profit"] == "0"
    assert summary["remaining_budget"] == 1000 - sum(
        Decimal(row["total_payment"]) for row in ledger
    )
    assert summary["cumulative_quality"] == sum(row["total_quality"] for row in ledger)
