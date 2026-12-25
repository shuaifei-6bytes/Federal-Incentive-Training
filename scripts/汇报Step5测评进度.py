"""只读汇报 Step-5 SQL 测评进度，不请求模型、不写实验产物。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "records/SQL能力评估_开启思考_Step5测评"
LOG = ROOT / "records/SQL能力评估_开启思考_Step5测评.log"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def count_files(folder: Path, pattern: str = "*.json") -> int:
    return sum(1 for _ in folder.glob(pattern)) if folder.exists() else 0


def main() -> None:
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = [part.decode("utf-8", "ignore") for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
            cwd = (proc / "cwd").resolve()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        script_args = {
            "scripts/SQL能力评估_开启思考.py",
            "scripts/续跑_Hy4_low.py",
            "scripts/续跑_跳过Hy4.py",
        }
        if (args and "python" in Path(args[0]).name
                and script_args.intersection(args) and "--live" in args and cwd == ROOT):
            pids.append(proc.name)

    print(f"时间：{datetime.now():%Y-%m-%d %H:%M:%S}")
    print("进程：" + ("、".join(pids) if pids else "未发现实验进程"))

    common = count_files(OUT / "公共训练")
    print(f"公共作答：{common}/100")
    feedback_path = OUT / "公共错题反馈.json"
    if feedback_path.exists():
        feedback = read_json(feedback_path)
        print(f"公共错题：{feedback.get('wrong', '?')}，五轮分配：{feedback.get('round_sizes', '?')}")

    skipped_hy4 = (OUT / "中止记录_Hy4.json").exists()
    for i in range(1, 6):
        cid = f"client_{i}"
        if i == 3 and skipped_hy4:
            print("client_3：已按用户指示跳过，不参与最终测评")
            continue
        skill_dir = OUT / "Skills" / cid
        versions = sum((skill_dir / f"v{n}.md").exists() for n in range(1, 6))
        reflections = sum(
            1 for path in skill_dir.glob("r*/*.json")
            if path.parent.name in {f"r{n}" for n in range(1, 6)}
        )
        print(f"{cid}：Skill版本 {versions}/5，反思记录 {reflections}")

    baseline = count_files(OUT / "验证/基线")
    print(f"无Skill验证：{baseline}/200")
    for i in range(1, 6):
        if i == 3 and skipped_hy4:
            continue
        folder = OUT / "验证" / f"client_{i}"
        done = count_files(folder)
        timeouts = 0
        if folder.exists():
            for path in folder.glob("*.json"):
                if read_json(path).get("timed_out"):
                    timeouts += 1
        print(f"client_{i}带Skill验证：{done}/200，超时 {timeouts}")

    summary = OUT / "客户端汇总.csv"
    if summary.exists():
        print("状态：已生成客户端汇总，实验进入收尾或已完成")
    if LOG.exists():
        stat = LOG.stat()
        print(f"日志更新：{datetime.fromtimestamp(stat.st_mtime):%H:%M:%S}，大小 {stat.st_size} 字节")
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-3:]:
            print("日志尾：" + line[:200])


if __name__ == "__main__":
    main()
