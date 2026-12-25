"""20 题客户端反思训练专用的作答预算与单次纠错。"""

import re
import time
from dataclasses import asdict

from .generation import MAX_NESTING, GenerationStopped, WorkStream
from .model import ChatModel, ModelError, reported_usage
from .runner import QuestionResult, TokenUsage
from .solver import SpreadsheetSolver


MAX_TOKENS = 1536
REQUEST_SECONDS = 60
QUESTION_SECONDS = 120
MAX_ATTEMPTS = 2

CORRECTIONS = {
    "repetition": "上次公式连续重复。换一种解法，不再嵌套同一函数。题意允许且数据完整时，可用 values 直接提交结果。",
    "truncated": "上次输出被截断。简化公式，同类单元格用一个矩形 range 和左上角公式批量填充，不逐格枚举。",
    "invalid_json": "上次正文不符合 JSON 要求。第一个非空字符必须是 {，只输出一个完整 JSON 对象，禁止解释、分析过程或代码围栏。",
    "invalid_edit": "上次操作无法执行。根据以下执行器错误修复操作，并重新提交完整 JSON。",
}
CONTENT_FAILURES = frozenset(CORRECTIONS)


class _WorkRequest:
    """每次只发一个 HTTP 请求，不复用脚本给反思模型加的多次退避。"""

    def __init__(self, model, limit, hint):
        self.model = model
        self.stream = WorkStream(limit)
        self.hint = hint
        self.sent = False

    def chat(self, client, messages, max_tokens, remaining):
        remaining = min(remaining, REQUEST_SECONDS)
        if remaining <= 0:
            raise TimeoutError("单题时限已到")
        notes = f"\n本次作答最多 {max_tokens} token，尽量在 800 token 内完成。"
        if self.hint:
            notes += "\n" + self.hint
        system = {**messages[0], "content": messages[0]["content"] + notes}
        self.sent = True
        return self.model.chat(
            client, [system, *messages[1:]], max_tokens, remaining, stream=self.stream
        )


def _failure_kind(exc):
    if isinstance(exc, GenerationStopped):
        return exc.kind
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ModelError) and (
        re.search(r"HTTP (429|5\d\d)\b", str(exc))
        or str(exc).startswith("模型请求失败")
    ):
        return "transport"
    return "failed"


class ClientWorkSolver:
    def __init__(self, model, grader, max_tokens, preview_chars, calc_timeout):
        # 运行能力解耦实验.py 以含 inner 的退避模型替换了入口的 ChatModel。
        # 这里只取单请求接口，Reflector 仍使用原来的模型和超时设置。
        self.model = getattr(model, "inner", model)
        if not isinstance(self.model, ChatModel):
            raise TypeError("客户端做题需要单请求 ChatModel")
        self.grader = grader
        self.max_tokens = min(max_tokens, MAX_TOKENS)
        self.preview_chars = preview_chars
        self.calc_timeout = calc_timeout

    @property
    def policy(self):
        return {
            "max_tokens_per_attempt": self.max_tokens,
            "max_attempts": MAX_ATTEMPTS,
            "max_tokens_per_question": self.max_tokens * MAX_ATTEMPTS,
            "request_timeout": min(REQUEST_SECONDS, self.model.request_timeout),
            "max_function_nesting": MAX_NESTING,
            "stream": True,
        }

    def __call__(self, client, question, root, remaining):
        deadline = time.monotonic() + min(remaining, QUESTION_SECONDS)
        attempts = []
        total = TokenUsage()
        hint = ""
        qid = question["question_id"]
        result = QuestionResult(qid, error="单题时限已到")
        for number in range(1, MAX_ATTEMPTS + 1):
            started = time.monotonic()
            if started >= deadline:
                break
            limit = min(
                self.max_tokens, self.max_tokens * MAX_ATTEMPTS - total.output_tokens
            )
            if limit <= 0:
                break
            request = _WorkRequest(self.model, limit, hint)
            solver = SpreadsheetSolver(
                request,
                self.grader,
                limit,
                self.preview_chars,
                self.calc_timeout,
            )
            try:
                # 每次重新读取原始工作簿，防止第一次局部写入影响纠错。
                result = solver(client, question, root, deadline - time.monotonic())
                if result.grader_error:
                    kind = "grader_error"
                elif result.execution_error:
                    kind = "invalid_edit"
                    result.error = "提交的操作无法执行"
                else:
                    kind = "correct" if result.is_correct else "incorrect"
            except Exception as exc:
                kind = _failure_kind(exc)
                result = QuestionResult(
                    qid,
                    trajectory=request.stream.text,
                    error=str(exc) or type(exc).__name__,
                    token_usage=reported_usage(request.stream.usage)
                    if request.sent
                    else TokenUsage(),
                )
            ended = time.monotonic()
            if ended >= deadline and kind in ("correct", "incorrect"):
                kind = "timeout"
                result.is_correct = False
                result.error = "单题总时限已到，未在限时内完成判分"
            total.add(result.token_usage)
            attempts.append(
                {
                    "attempt": number,
                    "status": kind,
                    "correction": hint,
                    "trajectory": result.trajectory,
                    "error": result.error,
                    "execution_error": result.execution_error,
                    "grader_error": result.grader_error,
                    "feedback": result.feedback,
                    "is_correct": result.is_correct,
                    "elapsed_seconds": ended - started,
                    "max_tokens": limit,
                    "streamed": request.stream.streamed,
                    "token_usage": asdict(result.token_usage),
                    "usage_reported": all(
                        request.stream.usage.get(k) is not None
                        for k in ("prompt_tokens", "completion_tokens")
                    ),
                }
            )
            if number == MAX_ATTEMPTS or ended >= deadline:
                break
            if kind in CONTENT_FAILURES:
                hint = CORRECTIONS[kind]
                if kind == "invalid_edit":
                    hint += "\n" + result.execution_error[:300]
            elif kind == "transport":
                # 限流、服务端或连接错误也占用同一个重试名额。
                if deadline - ended <= 5:
                    break
                time.sleep(5)
            elif kind != "timeout":
                # 正常判错、判分器故障、配置错误都不触发重答。
                break
        result.attempts = attempts
        result.token_usage = total
        return result
