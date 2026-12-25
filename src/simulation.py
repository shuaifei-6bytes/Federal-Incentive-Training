"""仅本地的流程测试替身。不导入网络客户端，不读取密钥。"""

import hashlib
import json

from src.client.assessment.runner import TokenUsage
from src.client.training.runner import ModelResponse
from src.client.training.sqlite_grader import SQLiteGrader


def _reply(messages, text):
    # 模拟计量仅用于检验数据流，按字符计数，不能用来估算模型费用。
    return ModelResponse(
        text,
        TokenUsage(
            input_tokens=sum(len(m["content"]) for m in messages),
            output_tokens=len(text),
            call_count=1,
        ),
    )


def _add(text):
    return json.dumps(
        {"op": "add", "target": "SQL 复核", "text": text}, ensure_ascii=False
    )


class MockClientGateway:
    rules = [
        "先从题意确认结果行的粒度。",
        "检查连接键是否会引入重复行。",
        "区分空值和数值零。",
        "按题意区分分组前后的筛选条件。",
        "检查排序方向和并列情况。",
    ]

    def chat(self, client, messages, max_tokens):
        tag = messages[0]["content"].splitlines()[0]
        body = messages[-1]["content"]
        if tag == "# work_prompt":
            # 相同客户端、题目和 Skill 得到相同判断，更新 Skill 后可变好或变差。
            digest = hashlib.sha256((client.client_id + body).encode()).digest()
            text = "SELECT 1" if digest[0] < 155 else "SELECT 0"
        elif tag in ("# reflect_prompt", "# reflect_retry_prompt"):
            text = _add(self.rules[(client.round_id - 1) % len(self.rules)])
        elif tag == "# verify_prompt":
            text = _add("修改已有规则后，复查原先答对的边界情况。")
        elif tag == "# compress_prompt":
            data = json.loads(body)
            text = "\n".join(
                dict.fromkeys(
                    (data["train_patch"] + "\n" + data["verify_patch"]).splitlines()
                )
            )
        else:
            raise ValueError(f"未知模拟客户端任务 {tag}")
        return _reply(messages, text)


class MockServerGateway:
    def chat(self, model_config, messages, max_tokens):
        tag = messages[0]["content"].splitlines()[0]
        data = json.loads(messages[1]["content"])
        skill = data["current_skill"]
        if tag == "# aggregate_prompt":
            selected = [p for p in data["patches"] if p["text"] not in skill]
            text = (
                "\n".join(json.dumps(p, ensure_ascii=False) for p in selected) or "[]"
            )
        elif tag == "# rewrite_prompt":
            text = skill or "# SQL 复核（离线模拟）"
            for patch in data["merged_patch"]:
                text += "\n- " + patch["text"]
        else:
            raise ValueError(f"未知模拟服务器任务 {tag}")
        return _reply(messages, text)


class MockGrader(SQLiteGrader):
    """仍通过只读 SQLite 执行两条查询，用受控结果触发复测的不同分支。"""

    simulated_reference = "SELECT 1"

    def grade(self, question, model_answer, database_root):
        fixture = {**question, "SQL": self.simulated_reference}
        return super().grade(fixture, model_answer, database_root)
