"""运行客户端初始能力评估。默认离线，只在指定 --live 时加载密钥。"""

from __future__ import annotations

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

import yaml

from src.client.client import Client

from .grader import SpreadsheetGrader, excel_path
from .model import ChatModel, OfflineModel
from .reflector import Reflector
from .runner import BATCHES, AssessmentRunner, load_questions, run_assessments
from .solver import SpreadsheetSolver
from .work import QUESTION_SECONDS, ClientWorkSolver


ROOT = Path(__file__).resolve().parents[3]


def _read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run(config, output_root, client_ids=None, *, live=False):
    specs = _read(ROOT / config["clients"])["clients"]
    chosen = client_ids if client_ids is not None else list(specs)
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - specs.keys():
        raise ValueError("客户端列表为空、重复或未配置")
    for key in (
        "request_timeout",
        "calc_timeout",
        "work_max_tokens",
        "reflect_max_tokens",
        "preview_chars",
        "max_workers",
        "time_limit",
    ):
        value = config[key]
        if key == "time_limit" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"配置项 {key} 需为正数")
        if key in {
            "request_timeout",
            "calc_timeout",
            "work_max_tokens",
            "reflect_max_tokens",
            "preview_chars",
            "max_workers",
        } and not isinstance(value, int):
            raise ValueError(f"配置项 {key} 需为整数")
    question_time_limit = config.get("question_time_limit")
    if question_time_limit is not None and (
        type(question_time_limit) not in (int, float)
        or not math.isfinite(question_time_limit)
        or question_time_limit <= 0
    ):
        raise ValueError("配置项 question_time_limit 需为正数或 None")
    paths = {(ROOT / specs[cid]["reflection_data_path"]).resolve() for cid in chosen}
    if len(paths) != 1:
        raise ValueError("所有客户端必须使用同一份反思训练题")
    question_path = excel_path(paths.pop())
    grader = SpreadsheetGrader(excel_path(ROOT / config["answers"]), cell_feedback=True)
    for q in load_questions(question_path):
        grader.check_question(q)

    if live:
        from dotenv import dotenv_values

        env = dotenv_values(ROOT / ".env", interpolate=False)

    clients = []
    models = {}
    prompts = ROOT / "prompts/client"
    for cid in chosen:
        spec = specs[cid]
        model_config = {
            k: v
            for k, v in spec.items()
            if not k.endswith("_data_path") and k not in ("cost_params", "exec_score")
        }
        extra = model_config.get("extra_body") or {}
        if set(extra) != {"thinking"} or extra["thinking"] != {"type": "disabled"}:
            raise ValueError(f"{cid} 必须统一使用 thinking.type=disabled 关闭思考")
        if live:
            name = spec["api_key_env"]
            key = os.environ.get(name) or env.get(name)
            if not key:
                raise ValueError(f"客户端 {cid} 未配置所需环境变量 {name}")
            models[cid] = ChatModel(key, config["request_timeout"])
        else:
            models[cid] = OfflineModel()
        clients.append(
            Client(
                client_id=cid,
                client_model=model_config,
                train_data_path=question_path,
                work_prompt=ROOT / config["server_assessment"]["work_prompt"],
                reflect_prompt=prompts / "assessment/reflect.md",
                verify_prompt=prompts / "verify.md",
                compress_prompt=prompts / "assessment/compress.md",
                cost_params={},
                reflect_times=BATCHES,
            )
        )

    def runner_factory(client):
        model = models[client.client_id]
        solver = ClientWorkSolver if live else SpreadsheetSolver
        return AssessmentRunner(
            solver(
                model,
                grader,
                config["work_max_tokens"],
                config["preview_chars"],
                config["calc_timeout"],
            ),
            Reflector(model, config["reflect_max_tokens"]),
            simulation=not live,
            question_time_limit=(
                min(QUESTION_SECONDS, question_time_limit or QUESTION_SECONDS)
                if live
                else question_time_limit
            ),
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not live:
        output_root = output_root / "records/simulations/assessment"
    return run_assessments(
        question_path,
        clients,
        config["time_limit"],
        BATCHES,
        output_root / "skills/assessment_skills",
        runner_factory,
        experiment_time=stamp,
        max_workers=config["max_workers"],
        records_root=output_root / "records/assessment",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/assessment.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--clients", nargs="+", help="例如 client_1 client_2，默认全部")
    parser.add_argument(
        "--live", action="store_true", help="使用已配置的真实模型，可能产生费用"
    )
    parser.add_argument(
        "--time-limit", type=float, help="覆盖每个客户端的评估总时限（秒）"
    )
    args = parser.parse_args()
    config = _read(args.config)
    if args.time_limit is not None:
        config["time_limit"] = args.time_limit
    print(
        "真实模型调用" if args.live else "离线模拟，不加载密钥、不调用模型。",
        flush=True,
    )
    results = run(config, args.output_root.resolve(), args.clients, live=args.live)
    for r in results:
        print(
            f"{r.client_id} 完成 {r.completed_questions}/{r.total_questions} 题，"
            f"反思成功 {r.successful_reflections} 次，尝试 {r.reflection_calls} 次。"
            f" {r.error or r.skill_path}",
            flush=True,
        )
    if any(not r.completed for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
