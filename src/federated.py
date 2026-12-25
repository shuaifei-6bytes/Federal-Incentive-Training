"""共用单轮训练流程。基础模式固定全员，激励模式按段竞价和结算。"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import yaml

from src.client.agent import ClientAgent
from src.client.assessment.runner import TokenUsage
from src.client.client import Client
from src.client.reflection.engine import ReflectionEngine, TokenCounter
from src.client.reflection.patches import PatchManager
from src.client.training.runner import Grader, LocalTrainer, ModelGateway
from src.common.records import save_json as _save
from src.common.skill_tokens import (
    SKILL_ENCODING,
    SKILL_TOKEN_BASIS,
    build_token_counter,
    count_skill_tokens,
    normalize_skill,
)
from src.incentives import IncentiveTask
from src.server.aggregation import ServerAggregator, ServerModelGateway
from src.server.server import PatchSubmission, Server


ROOT = Path(__file__).resolve().parents[1]


def read_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _clients(config: dict, output: Path) -> dict[str, Client]:
    prompts = ROOT / "prompts/client"
    specs = read_config(ROOT / config["clients"])["clients"]
    if not specs:
        raise ValueError("参训名单为空")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", cid) for cid in specs):
        raise ValueError("非法客户端标识")
    return {
        cid: Client(
            client_id=cid,
            client_model={
                k: v
                for k, v in spec.items()
                if not k.endswith("_data_path")
                and k not in ("cost_params", "exec_score")
            },
            train_data_path=ROOT / spec["train_data_path"],
            work_prompt=prompts / "work.md",
            reflect_prompt=prompts / "reflect.md",
            verify_prompt=prompts / "verify.md",
            compress_prompt=prompts / "compress.md",
            cost_params=spec.get("cost_params") or {},
            exec_score=spec.get("exec_score"),
            reflect_times=config["reflect_times"],
            reflect_max_token=spec.get("reflect_max_token", 600)
            if (
                spec.get("extra_body", {}).get("enable_thinking") is False
                or spec.get("extra_body", {}).get("thinking", {}).get("type")
                == "disabled"
            )
            else spec.get("reflect_max_token", 1000),
            client_skill=output / "skills/v0.md",
            history_skill=output / "skills",
            history_patch=output / "patches/uploaded" / f"{cid}.jsonl",
            question_record=output / "question_record",
        )
        for cid, spec in specs.items()
    }


def _run_round(pool, agents, aggregator, output, k, sizes, has_next, simulation):
    server = aggregator.server
    jobs = {
        pool.submit(agents[cid].prepare, k, size): cid for cid, size in sizes.items()
    }
    packets = []
    for order, job in enumerate(as_completed(jobs), 1):
        cid = jobs[job]
        submission = PatchSubmission(cid, k, job.result(), order)
        packets.append(submission)
        agents[cid].acknowledge(submission)

    merged = aggregator.aggregate(k, server.current_skill, packets)
    if not merged.success:
        raise RuntimeError(merged.error)
    new_path = server.Server_history_skills / f"v{k}.md"
    if new_path.read_text(encoding="utf-8") != merged.new_skill:
        raise ValueError("下发正文与服务器记录不一致")

    # 同一版本下发后并发重做原题，主线程等待每个客户端完成复测和验证反思。
    jobs = {pool.submit(agents[cid].retest, new_path, has_next): cid for cid in sizes}
    clients = {}
    usage = TokenUsage()
    usage.add(merged.token_usage)
    for job in as_completed(jobs):
        cid = jobs[job]
        details = job.result()
        if (
            details["client_id"] != cid
            or details["round_id"] != k
            or len(details["question_ids"]) != sizes[cid]
        ):
            raise RuntimeError(f"{cid} 的复测回执与本轮任务不符")
        details["simulation"] = simulation
        _save(output / "client_history" / cid / f"round_{k}.json", details)
        clients[cid] = details
        usage.add(TokenUsage(**details["token_usage"]))
        if server.current_segment is not None:
            server.acknowledge_retest(details["segment_id"], k, cid)
        else:
            server.current_round.retest_acks.add(cid)
    if server.current_round.retest_acks != set(sizes):
        raise RuntimeError("复测回执不完整")
    count = sum(sizes.values())
    summary = {
        "round_id": k,
        "segment_id": server.current_segment.segment_id
        if server.current_segment
        else None,
        "is_segment_end": server.current_round.is_segment_end,
        "data_sizes": sizes,
        "simulation": simulation,
        "train_version": k - 1,
        "retest_version": k,
        "train_questions": count,
        "retest_questions": count,
        "train_correct": sum(c["train_correct"] for c in clients.values()),
        "retest_correct": sum(c["retest_correct"] for c in clients.values()),
        "question_errors": sum(c["question_errors"] for c in clients.values()),
        "client_warnings": sum(len(c["warnings"]) for c in clients.values()),
        "verification_calls": sum(
            c["verify_triggered"] + c["previous_segment_verified"]
            for c in clients.values()
        ),
        "verify_patches": sum(
            bool(c["next_verify_patch"]) + c["previous_segment_patch"]
            for c in clients.values()
        ),
        "submissions": len(packets),
        "receipt_order": [p.client_id for p in packets],
        "retest_acks": len(server.current_round.retest_acks),
        "merged_edits": len(merged.merged_patch.splitlines()),
        "skipped": merged.skipped,
        "skill_tokens": merged.skill_token_count,
        "skill_token_basis": (
            SKILL_TOKEN_BASIS if aggregator.token_counter is count_skill_tokens else "custom"
        ),
        "skill_token_limit": server.server_max_token,
        "server_calls": merged.token_usage.call_count,
        "server_usage": asdict(merged.token_usage),
        "total_usage": asdict(usage),
    }
    _save(output / "rounds" / f"round_{k}.json", summary)
    return summary


def prepare_task(config, output, token_counter=None, *, simulation, assess_first=False):
    """只校验本地配置和现有分数，不创建目录、不调用模型。"""
    mode = config.get("mode", "basic")
    if mode not in ("basic", "incentive") or (assess_first and mode != "incentive"):
        raise ValueError("训练模式无效，初始化评估仅用于激励模式")
    keys = ["reflect_times", "work_max_tokens", "skill_max_tokens"]
    if mode == "basic":
        keys += ["rounds", "questions_per_round"]
    for key in keys:
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    standard = build_token_counter(config.get("token_encoding", SKILL_ENCODING))
    if token_counter is None:
        token_counter = standard
    clients = _clients(config, output)
    initial = config.get("initial_skill")
    skill = normalize_skill((ROOT / initial).read_text(encoding="utf-8")) if initial else ""
    server = Server(
        server_model=read_config(ROOT / config["server"])["server"],
        server_prompt=ROOT / "prompts/server/aggregate.md",
        rewrite_prompt=ROOT / "prompts/server/rewrite.md",
        Server_history_skills=output / "skills",
        current_skill=skill,
        skill_token_count=token_counter(skill),
        server_max_token=config["skill_max_tokens"],
    )
    if server.skill_token_count > server.server_max_token:
        raise ValueError(
            f"初始 Skill 为 {server.skill_token_count} token，超过上限 {server.server_max_token}"
        )
    task = None
    if mode == "incentive":
        task = IncentiveTask(
            config,
            clients,
            server,
            output,
            simulation=simulation,
            assess_first=assess_first,
        )
        if assess_first:
            _assessment_config(config)
    return clients, server, task


def _assessment_config(config):
    assessment = read_config(ROOT / config["assessment"])
    for path, key in (
        (assessment["clients"], "clients"),
        (assessment["server_assessment"]["server"], "server"),
    ):
        if (ROOT / path).resolve() != (ROOT / config[key]).resolve():
            raise ValueError("初始化评估和训练必须使用同一客户端及服务器配置")
    return assessment


def _assess(config, output, simulation):
    """只在显式要求时执行一次，评估 Skill 与全局 v0 分开存放。"""
    from src.client.assessment.__main__ import run as generate_skills
    from src.server.assessment import run_assessment

    assessment = _assessment_config(config)
    results = generate_skills(assessment, output, live=not simulation)
    failed = [r.client_id for r in results if not r.completed]
    if failed:
        raise RuntimeError(f"以下客户端未完成初始化评估 {failed}")
    folder = results[0].skill_path.parent.parent
    scores = run_assessment(assessment, folder, output, live=not simulation)
    return scores / "scores.json"


def run_training(
    config: dict,
    output: Path,
    *,
    client_gateway: ModelGateway,
    server_gateway: ServerModelGateway,
    grader: Grader,
    token_counter: TokenCounter = count_skill_tokens,
    simulation: bool = False,
    assess_first: bool = False,
) -> dict:
    """模型、判分器与正文计数器由调用方提供。每次运行独占一个新目录。"""
    clients, server, task = prepare_task(
        config, output, token_counter, simulation=simulation, assess_first=assess_first
    )
    skill = server.current_skill
    aggregator = ServerAggregator(
        server,
        server_gateway,
        token_counter,
        participants=None if task else list(clients),
        rounds_per_segment=task.rounds if task else 5,
        merged_dir=output / "patches/merged",
    )

    def provide_skill(cid, k):
        path = clients[cid].client_skill
        if path != server.Server_history_skills / f"v{k - 1}.md":
            raise ValueError(f"{cid} 未收到训练版本 v{k - 1}")
        return path.read_text(encoding="utf-8"), k - 1

    trainer = LocalTrainer(
        clients,
        client_gateway,
        grader,
        provide_skill,
        database_root=ROOT / config["databases"],
        max_tokens=config["work_max_tokens"],
        simulation=simulation,
    )
    reflection = ReflectionEngine(clients, client_gateway, token_counter=token_counter)
    patches = PatchManager(client_gateway, token_counter)
    agents = {}
    if output.exists():
        raise FileExistsError(f"运行目录已存在 {output}")
    for cid, client in clients.items():
        available = trainer.load_pool(cid)
        if not task and available < config["rounds"] * config["questions_per_round"]:
            raise ValueError(
                f"{cid} 仅有 {available} 道新题，本次需要 "
                f"{config['rounds'] * config['questions_per_round']} 道"
            )
        agents[cid] = ClientAgent(client, trainer, reflection, patches)

    output.mkdir(parents=True, exist_ok=False)
    server.Server_history_skills.mkdir()
    (output / "skills/v0.md").write_text(skill, encoding="utf-8", newline="")
    if assess_first:
        scores = _assess(config, output / "initial_assessment", simulation)
        task.attach_scores(scores)
        config = {**config, "scores_path": str(scores.resolve())}
    _save(
        output / "run.json",
        {
            "simulation": simulation,
            "config": config,
            "participants": list(clients),
            "abilities": {
                cid: {"exec_score": c.exec_score, "reflect_score": c.reflect_score}
                for cid, c in clients.items()
            }
            if task
            else {},
            "grader": type(grader).__name__,
            "client_gateway": type(client_gateway).__name__,
            "server_gateway": type(server_gateway).__name__,
            "count_unit": "tokens" if token_counter is count_skill_tokens else "custom",
            "skill_token_basis": (
                SKILL_TOKEN_BASIS if token_counter is count_skill_tokens else "custom"
            ),
            "initial_skill_tokens": server.skill_token_count,
        },
    )
    history = []
    usage = TokenUsage()
    with ThreadPoolExecutor(max_workers=len(agents)) as pool:
        while True:
            if task:
                sizes = task.recruit(
                    agents, {cid: trainer.load_pool(cid) for cid in agents}
                )
                if sizes is None:
                    break
                block = task.rounds
            else:
                sizes = dict.fromkeys(agents, config["questions_per_round"])
                block = config["rounds"]
            for local in range(1, block + 1):
                k = len(history) + 1
                step = _run_round(
                    pool,
                    agents,
                    aggregator,
                    output,
                    k,
                    sizes,
                    local < block,
                    simulation,
                )
                history.append(step)
                usage.add(TokenUsage(**step["total_usage"]))
                print(
                    f"第 {k} 轮 v{k - 1} -> v{k}，收包 {step['submissions']}，"
                    f"复测回执 {step['retest_acks']}，验证补丁 {step['verify_patches']}，"
                    f"作答错误记录 {step['question_errors']}",
                    flush=True,
                )
            if not task:
                break
            task.settle()
    server.is_final = True
    metrics = (
        "train_questions",
        "retest_questions",
        "question_errors",
        "client_warnings",
        "submissions",
        "retest_acks",
        "verification_calls",
        "verify_patches",
        "server_calls",
    )
    rounds = len(history)
    summary = {
        "status": "completed",
        "simulation": simulation,
        "clients": len(agents),
        "rounds": rounds,
        "questions_per_round": None if task else config["questions_per_round"],
        **(task.summary() if task else {}),
        "final_skill": f"skills/v{rounds}.md",
        "total_usage": asdict(usage),
        "totals": {key: sum(r[key] for r in history) for key in metrics},
        "history": history,
    }
    _save(output / "summary.json", summary)
    return summary
