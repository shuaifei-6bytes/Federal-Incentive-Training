"""联邦 Skill 训练入口。默认基础离线模式，正式激励训练需显式开启。"""

import argparse
import math
from datetime import datetime
from pathlib import Path

from src.common.skill_tokens import SKILL_ENCODING
from src.federated import ROOT, prepare_task, read_config, run_training
from src.simulation import MockClientGateway, MockGrader, MockServerGateway


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--incentive", action="store_true", help="按预算分段招募")
    parser.add_argument(
        "--live", action="store_true", help="激励模式使用真实接口，可能产生费用"
    )
    parser.add_argument(
        "--check", action="store_true", help="仅检查本地配置，不启动任务"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scores", dest="scores_path", help="已完成的 scores.json")
    source.add_argument(
        "--assess", action="store_true", help="开训前重新执行一次能力评估"
    )
    parser.add_argument("--budget", dest="total_budget")
    parser.add_argument("--N", dest="clients_per_round", type=int)
    parser.add_argument("--H", dest="rounds_per_segment", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--questions-per-round", type=int)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    default = "incentive.yaml" if args.incentive else "basic.yaml"
    config = read_config(args.config or ROOT / "configs" / default)
    incentive = config.get("mode") == "incentive"
    overrides = (
        "total_budget",
        "scores_path",
        "clients_per_round",
        "rounds_per_segment",
        "alpha",
        "seed",
    )
    if incentive:
        if args.rounds is not None or args.questions_per_round is not None:
            parser.error("激励模式由预算和申报题量控制，不能指定固定轮数或统一题量")
        timeout = config.get("request_timeout", 120)
        if (
            type(timeout) not in (float, int)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            parser.error("request_timeout 必须是正数")
    else:
        if (
            args.incentive
            or args.live
            or args.assess
            or any(getattr(args, k) is not None for k in overrides)
        ):
            parser.error("请使用 --incentive 或指定激励配置")
        overrides = ("rounds", "questions_per_round")
    for key in overrides:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.assess:
        config["scores_path"] = None
    return args, config


def main(argv=None):
    args, config = parse_options(argv)
    root = args.output_root or ROOT / "records" / (
        "training" if args.live else "simulations"
    )
    output = root.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.check:
        clients, _, _ = prepare_task(
            config,
            output,
            simulation=not args.live,
            assess_first=args.assess,
        )
        print(
            f"已检查 {len(clients)} 个客户端的本地配置和初始 Skill 长度（{SKILL_ENCODING}）。"
            "未加载密钥或启动任务。"
        )
        return
    if args.live:
        from src.client.training.sqlite_grader import SQLiteGrader
        from src.common.model_client import TrainingGateway

        clients, server, _ = prepare_task(
            config, output, simulation=False, assess_first=args.assess
        )
        specs = [c.client_model for c in clients.values()] + [server.server_model]
        client_gateway = server_gateway = TrainingGateway(
            specs, config.get("request_timeout", 120), ROOT / ".env"
        )
        grader = SQLiteGrader()
        print(f"正式激励训练，真实模型调用可能产生费用。结果目录 {output}", flush=True)
    else:
        client_gateway, server_gateway = MockClientGateway(), MockServerGateway()
        grader = MockGrader()
        print(f"离线模拟，不调用大模型 API。结果目录 {output}", flush=True)
    summary = run_training(
        config,
        output,
        client_gateway=client_gateway,
        server_gateway=server_gateway,
        grader=grader,
        simulation=not args.live,
        assess_first=args.assess,
    )
    print(summary["totals"])
    if summary["totals"]["question_errors"] or summary["totals"]["client_warnings"]:
        raise SystemExit("训练存在异常，请检查客户端记录")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
