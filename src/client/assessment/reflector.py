"""每批把训练记录交给客户端模型，由模型生成完整的新版 Skill。"""

import json

from .runner import BATCH_SIZE, ReflectionResult
from .solver import FUNCTIONS
from .work import CONTENT_FAILURES


def _question(number, q):
    # 只缩短发给反思模型的副本，原始轨迹仍由 runner 完整保存。
    trajectory = q.trajectory
    clipped = len(trajectory) > 4096
    if clipped:
        trajectory = trajectory[:2048] + "\n…中间省略…\n" + trajectory[-2048:]
    prior = []
    for attempt in q.attempts[:-1]:
        text = attempt["trajectory"]
        prior.append(
            {
                "status": attempt["status"],
                "error": attempt["error"],
                "execution_error": attempt["execution_error"],
                "trajectory": text[:512] + "\n…中间省略…\n" + text[-512:]
                if len(text) > 1024
                else text,
                "trajectory_clipped": len(text) > 1024,
            }
        )
    content_failure = any(a["status"] in CONTENT_FAILURES for a in q.attempts)
    return {
        "number": number,
        "instruction": q.instruction,
        "answer_position": q.answer_position,
        "trajectory": trajectory,
        "trajectory_clipped": clipped,
        "is_correct": q.is_correct,
        "feedback": q.feedback,
        "execution_error": q.execution_error,
        "error": q.error,
        "grader_error": q.grader_error,
        "prior_attempts": prior,
        "can_revise": content_failure
        or (
            not q.is_correct
            and not q.grader_error
            and bool(
                "截断" in q.error or (not q.error and (q.execution_error or q.feedback))
            )
        ),
    }


class Reflector:
    def __init__(self, model, max_tokens: int):
        self.model = model
        self.max_tokens = max_tokens

    def __call__(self, client, results, skill_text, remaining):
        if len(results) != BATCH_SIZE or len({q.skill_version for q in results}) != 1:
            raise ValueError("反思需使用同一版 Skill 的 5 道题")
        version = results[0].skill_version
        first = skill_text if version == 1 else ""
        if version >= 2:
            first = client.client_skill.with_name("v1.md").read_text(encoding="utf-8")
        data = {
            "version": version,
            "first_skill": first,
            "skill": skill_text,
            "allowed_functions": sorted(FUNCTIONS),
            "questions": [_question(i, q) for i, q in enumerate(results, 1)],
        }
        prompt = client.reflect_prompt.read_text(encoding="utf-8")
        if any(q["prior_attempts"] for q in data["questions"]):
            prompt += (
                "\n每题主字段是最后一次作答，prior_attempts 是之前失败的尝试。"
                "即使后来答对，也要检查首次重复生成、输出截断、格式或操作错误，"
                "对照纠正后的做法提炼可复用修复。超时和服务故障本身不能作为解题错误依据。"
            )
        messages = [
            {
                "role": "system",
                "content": prompt,
            },
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        response = self.model.chat(client, messages, self.max_tokens, remaining)
        return ReflectionResult(response.content.strip(), response.token_usage)
