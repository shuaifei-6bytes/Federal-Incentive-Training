"""给十客户端 pre_test 的原始回答评分。宿主机只需 Python 3.10+ 标准库和本地 Linux Docker。

在项目根目录按顺序运行
    python -X utf8 scripts/评分客户端任务执行能力.py --check
    python -X utf8 scripts/评分客户端任务执行能力.py --prepare
    python -X utf8 scripts/评分客户端任务执行能力.py

--check 只校验题卷和记录。--prepare 只构建和检查镜像，首次需要联网，不读取实验回答。
正式评分不联网。中断后重复最后一条命令，沿用已保存的结果，重试评分器异常。
若有待复核题，阅读 待复核.json，在 复核选择.json 内将 null 改为最终字母，
没有唯一答案则填 "-"。再次运行同一命令更新汇总。复核清单不提供标准答案。

主成绩分母为 200，截断、超时、空答记零。另列截断文本按原样判分的敏感性结果。
仅在相应口径没有待复核项和判分异常时发布该口径的总分和排名。
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
EXAM = ROOT / "dataset/buyer/pre_test"
RAW = ROOT / "records/十客户端无技能综合测试_200题"
OUTPUT = ROOT / "records/十客户端无技能综合评分_200题"
CLIENTS = [f"client_{i}" for i in range(1, 11)]
BENCH = ("ifbench", "mmlu_pro", "livecodebench", "mmlu_formal_logic")
LABELS = ("指令遵循", "综合推理", "编程", "形式逻辑")
OPTIONS = {"mmlu_pro": "ABCDEFGHIJ", "mmlu_formal_logic": "ABCD"}
CASE_SECONDS = 6
IF_REV = "36e538d6c7fd293a810c662db36f2e359f87855d"
IF_HASH = "65b7bb7f5f3da2674b348e6a7c20c4aa325cbb7410c67431b3e1752d51ab2896"
IMAGE = f"local/pretest-grader:{IF_REV[:12]}-1"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write(path, text.encode("utf-8", errors="backslashreplace"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def load_data():
    """仅校验文件、编号和状态。此处不提取作答、不比较答案。"""
    manifest = read(EXAM / "manifest.json")
    run = read(RAW / "run.json")
    hashes = manifest["files"]
    for name in ["inputs.jsonl", "server/grading.jsonl"] + [
        f"server/cases/buyer_pre_test_{i:04d}.json.gz" for i in range(101, 151)
    ]:
        require(sha((EXAM / name).read_bytes()) == hashes[name], f"题库校验失败 {name}")
    require(run["inputs_sha256"] == hashes["inputs.jsonl"], "实验使用的题卷与当前题卷不一致")
    require(set(run["clients"]) == set(CLIENTS), "实验清单并非预期的十个客户端")
    questions = {}
    for name in ("inputs.jsonl", "server/grading.jsonl"):
        rows = [json.loads(s) for s in (EXAM / name).read_bytes().splitlines() if s.strip()]
        require(len(rows) == 200, f"{name} 应有 200 题")
        for i, row in enumerate(rows):
            qid = f"buyer_pre_test_{i + 1:04d}"
            bench = BENCH[i // 50]
            require((row["question_id"], row["benchmark"]) == (qid, bench), f"题目错位 {qid}")
            questions.setdefault(qid, {}).update(row)
            if name == "server/grading.jsonl":
                if bench in OPTIONS:
                    require(row["answer"] in list(OPTIONS[bench]), f"无效选项 {qid}")
                elif bench == "livecodebench":
                    require(row["test_file"] == f"server/cases/{qid}.json.gz", f"用例错位 {qid}")

    data = {}
    counts = Counter()
    raw_hash = hashlib.sha256((RAW / "run.json").read_bytes())
    for cid in CLIENTS:
        folder = RAW / cid
        require(
            {p.stem for p in folder.glob("buyer_pre_test_*.json")} == set(questions),
            f"{cid} 题号不全或存在多余记录",
        )
        data[cid] = {}
        for qid, q in questions.items():
            raw = (folder / f"{qid}.json").read_bytes()
            raw_hash.update(hashlib.sha256(raw).digest())
            a = json.loads(raw)
            require(
                a["client_id"] == cid
                and a["question_id"] == qid
                and a["model"] == run["clients"][cid]["model"]
                and a["benchmark"] == q["benchmark"],
                f"记录错位 {cid}/{qid}",
            )
            require(
                a["status"] in ("completed", "timeout", "error") and isinstance(a["answer"], str),
                f"记录未结束或格式异常 {cid}/{qid}",
            )
            if a["status"] == "error":
                require(
                    a["error"] in ("输出被截断", "模型未返回正文"),
                    f"{cid}/{qid} 存在未约定处理方式的接口异常，请先检查",
                )
            data[cid][qid] = a
            counts[a["error"] or a["status"]] += 1
    print(f"题卷与 {len(data)} × {len(questions)} 份作答校验通过，状态统计 {dict(counts)}")
    signature = {
        "answers_sha256": raw_hash.hexdigest(),
        "exam_sha256": sha((EXAM / "manifest.json").read_bytes()),
        "script_sha256": sha(Path(__file__).read_bytes()),
    }
    return questions, data, signature


# docker build 仅接收下方 Dockerfile，不传项目目录、作答或密钥。
# upstream https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d
DOCKERFILE = f"""FROM python:3.12-slim
ENV NLTK_DATA=/opt/nltk_data PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt
RUN python -m pip install --no-cache-dir absl-py==2.3.1 langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.1 emoji==2.14.1 syllapy==0.8.0
RUN python -c "import urllib.request,hashlib,zipfile,io; data=urllib.request.urlopen('https://codeload.github.com/allenai/IFBench/zip/{IF_REV}',timeout=120).read(); assert hashlib.sha256(data).hexdigest()=='{IF_HASH}'; zipfile.ZipFile(io.BytesIO(data)).extractall('/opt')"
WORKDIR /opt/IFBench-{IF_REV}
RUN python -m nltk.downloader -d /opt/nltk_data -e punkt punkt_tab stopwords averaged_perceptron_tagger_eng
RUN python -c "import evaluation_lib as e; import nltk; [nltk.data.find(p) for p in ('tokenizers/punkt','tokenizers/punkt_tab','corpora/stopwords','taggers/averaged_perceptron_tagger_eng')]; assert callable(e.test_instruction_following_loose)"
"""


def docker_text(*args):
    proc = subprocess.run(["docker", *args], capture_output=True, timeout=25)
    if proc.returncode:
        raise RuntimeError(
            "Docker 不可用，请确认本地 Docker Desktop 已启动且使用 Linux 容器。"
            + proc.stderr.decode("utf-8", "replace")[-400:]
        )
    return proc.stdout.decode().strip()


def get_image(prepare=False):
    host = docker_text("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    for endpoint in (host, os.environ.get("DOCKER_HOST") or host):
        require(endpoint.startswith(("unix:///", "npipe:////./pipe/")), "本实验只允许本机 Docker 引擎")
    require(docker_text("version", "--format", "{{.Server.Os}}") == "linux", "需要 Linux 容器")
    if prepare:
        subprocess.run(["docker", "build", "--tag", IMAGE, "-"], input=DOCKERFILE.encode(), check=True)
    try:
        return docker_text("image", "inspect", "--format", "{{.Id}}", IMAGE)
    except RuntimeError as exc:
        raise RuntimeError("尚无评分镜像，请先使用 --prepare 准备环境") from exc


def sandbox(image, program, payload, seconds):
    """每次启用独立容器，禁网，不挂载主机目录。用标准输入传数据。"""
    name = "pretest-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=32",
        "--memory=1024m",
        "--memory-swap=1024m",
        "--cpus=1",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--log-driver=none",
        "--env=HOME=/tmp",
        "--env=PYTHONHASHSEED=0",
        "--env=OPENBLAS_NUM_THREADS=1",
    ]
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY"):
        cmd.extend([f"--env={key}=", f"--env={key.lower()}="])
    cmd.extend([image, "python", "-B", "-u", "-c", program])
    try:
        proc = subprocess.run(
            cmd, input=json.dumps(payload, ensure_ascii=True).encode(), capture_output=True, timeout=seconds
        )
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=20)
        raise
    if proc.returncode:
        message = f"评分容器退出码 {proc.returncode}，请检查 Docker 资源和镜像"
        if program == PROBE:
            message += proc.stderr.decode("utf-8", "replace")[-1200:]
        raise RuntimeError(message)
    return json.loads(proc.stdout)


PROBE = r"""
import json, os, sys, tempfile
from evaluation_lib import InputExample, test_instruction_following_loose
from ifbench.instructions_registry import INSTRUCTION_DICT
import nltk
assert os.getuid() != 0
with tempfile.TemporaryFile(dir="/tmp") as f:
    f.write(b"ok")
nltk.pos_tag(nltk.word_tokenize("Read this."))
nltk.corpus.stopwords.words("english")
print(json.dumps(sorted(INSTRUCTION_DICT)))
"""


def check_environment(image):
    supported = set(sandbox(image, PROBE, {}, 60))
    required = {
        key
        for line in (EXAM / "server/grading.jsonl").read_bytes().splitlines()
        for key in json.loads(line).get("instruction_id_list", [])
    }
    require(required <= supported, f"IFBench 缺少约束 {sorted(required - supported)}")


# 由官方接口完成 prompt-loose 的全部变体和多约束合并，不修改回答或自行放宽条件。
IF_WORKER = r"""
import copy, json, random, sys
stream, sys.stdout = sys.stdout, sys.stderr
from evaluation_lib import InputExample, test_instruction_following_loose
out = {}
for qid, item in json.load(sys.stdin).items():
    try:
        random.seed(int(item["source_id"]))
        prompt = item["instruction"]
        example = InputExample(key=int(item["source_id"]), prompt=prompt,
            instruction_id_list=item["instruction_id_list"], kwargs=copy.deepcopy(item["kwargs"]))
        result = test_instruction_following_loose(example, {prompt: item["response"]})
        out[qid] = {"correct": bool(result.follow_all_instructions),
                    "constraints": [bool(b) for b in result.follow_instruction_list]}
    except Exception as exc:
        out[qid] = {"grader_error": type(exc).__name__ + ": " + str(exc)[:300]}
print(json.dumps(out), file=stream)
"""

# 每份提交一个容器，每个用例一个新解释器。只向容器发送输入，期望值留在宿主端。
# 子进程无宿主挂载，限时且限输出。按 LiveCodeBench 的习惯统一提供常用标准库和类型名。
CODE_WORKER = r"""
import json, os, resource, subprocess, sys, tempfile
from pathlib import Path

job = json.load(sys.stdin)
source = Path("/tmp/submission.py")
source.write_text(job["code"], encoding="utf-8")
resource.setrlimit(resource.RLIMIT_FSIZE, (8*1024*1024, 8*1024*1024))
child = '''
import contextlib, json, sys, os
from pathlib import Path
sys.setrecursionlimit(50000)
fn = sys.argv[1]
scope = {"__name__": "solution" if fn else "__main__", "__file__": "/tmp/submission.py"}
for module in ("string","re","datetime","collections","heapq","bisect","copy","math",
               "random","statistics","itertools","functools","operator","io","sys","json","builtins","typing"):
    exec("from " + module + " import *", scope)
    if module not in ("builtins", "typing"):
        exec("import " + module, scope)
program = compile(Path("/tmp/submission.py").read_bytes(), "/tmp/submission.py", "exec")
if fn:
    args = [json.loads(line) for line in sys.stdin.read().splitlines()]
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        exec(program, scope)
        target = scope["Solution"]() if "Solution" in scope else scope
        method = target[fn] if target is scope else getattr(target, fn)
        answer = method(*args)
    print(json.dumps(answer, allow_nan=False))
else:
    exec(program, scope)
'''
outputs = []
total = 0
failure = None
for value in job["inputs"]:
    with tempfile.TemporaryFile(dir="/tmp") as f:
        try:
            p = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", child, job["fn"]],
                input=value.encode("utf-8"), stdout=f, stderr=subprocess.DEVNULL,
                env={"HOME":"/tmp","LANG":"C.UTF-8"}, cwd="/tmp", timeout=job["seconds"])
        except subprocess.TimeoutExpired:
            failure = "time_limit"
            break
        if p.returncode != 0:
            failure = "runtime_error"
            break
        total += f.tell()
        if f.tell() >= 8*1024*1024 or total > 24*1024*1024:
            failure = "output_limit"
            break
        f.seek(0)
        try:
            outputs.append(f.read().decode("utf-8"))
        except UnicodeError:
            failure = "bad_output"
            break
print(json.dumps({"outputs": outputs, "failure": failure}, ensure_ascii=False))
"""


def extract_choice(response, allowed):
    """只根据作答提取选项。歧义或多个冲突的结论交给人工复核。"""
    text = re.sub(r"[\x60*_#]", "", response).strip()
    text = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([A-Za-z])\}", r"\1", text)
    text = text.replace("$", "").replace(r"\(", "").replace(r"\)", "")
    letter = r"[\(\[（]?\s*([A-Ja-j])\s*[\)\]）]?"
    lone = re.fullmatch(letter + r"\s*[.。!！]?", text)
    if lone and lone[1].upper() in allowed:
        return lone[1].upper(), "letter"

    picks = re.findall(r"\\boxed\s*\{\s*([A-Ja-j])\s*\}", text)
    phrase = (
        r"(?i:\b(?:final\s+answer|(?:the\s+)?(?:correct|best)\s+(?:answer|choice|option)"
        r"|answer|i\s+(?:choose|select))\b|(?:最终|正确)?答案|故选)"
        r"\s*(?i:is\b|would be\b|为|是)?\s*[:：=]?\s*(?i:option\b|choice\b)?\s*"
    )
    for hit in re.finditer(phrase + letter + r"(?![A-Za-z0-9])", text):
        rest = text[hit.end() :].lstrip()
        if re.match(r"(?i:^(?:or\b|and\b|/|、|,?\s*[A-J]\b|或|和))", rest):
            return None, "ambiguous"
        if hit[1].isupper() or not rest:
            picks.append(hit[1])
    # 独立一行的字母可以表示最终结论，多行列出不同字母时不能直接取末项。
    single_lines = [
        m[1] for line in text.splitlines() if (m := re.fullmatch(letter + r"\s*[.。!！]?", line.strip()))
    ]
    if single_lines and (picks or re.fullmatch(letter + r"\s*[.。!！]?", text.splitlines()[-1].strip())):
        picks.extend(single_lines)
    unique = {p.upper() for p in picks}
    if len(unique) == 1 and unique <= set(allowed):
        return unique.pop(), "explicit"
    return None, "ambiguous"


def extract_code(text):
    """按出现顺序只取最后一个 Python 代码块，从不按运行结果挑选候选。"""
    fences = re.findall(
        r"(?ms)^[ \t]*(?:\x60{3}|~~~)[ \t]*([^\n]*)\n(.*?)(?:^[ \t]*(?:\x60{3}|~~~)[ \t]*\r?$|\Z)", text
    )
    for languages in ({"python", "py", "python3", "py3"}, {""}):
        blocks = [body for lang, body in fences if lang.strip().lower() in languages]
        if blocks:
            return blocks[-1], len(fences)
    return text, len(fences)


def same_stdout(got, expected):
    # 同一行先比较文本，再按十进制数列精确比较。保留行序，不允许浮点容差。
    a = [s.strip() for s in got.strip().split("\n")]
    b = [s.strip() for s in expected.strip().split("\n")]
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x != y:
            try:
                if list(map(Decimal, x.split())) != list(map(Decimal, y.split())):
                    return False
            except (ValueError, InvalidOperation):
                return False
    return True


def grade_code(image, q, text):
    code, blocks = extract_code(text)
    tests = json.loads(gzip.decompress((EXAM / q["test_file"]).read_bytes()))
    fn = q["metadata"].get("func_name") or ""
    for group in ("public", "private"):
        require(len(tests[group]) == q["case_counts"][group] > 0, "用例数量不符")
    cases = tests["public"] + tests["private"]
    require(all(t["testtype"] == ("functional" if fn else "stdin") for t in cases), "用例类型不符")
    payload = {"code": code, "fn": fn, "inputs": [t["input"] for t in cases], "seconds": CASE_SECONDS}
    run = sandbox(image, CODE_WORKER, payload, 45 + len(cases) * (CASE_SECONDS + 1))
    outputs, failure = run["outputs"], run["failure"]
    require(
        isinstance(outputs, list)
        and (
            (not failure and len(outputs) == len(cases))
            or (
                failure in ("time_limit", "runtime_error", "output_limit", "bad_output")
                and len(outputs) < len(cases)
            )
        ),
        "代码容器返回的用例数异常",
    )
    passed = 0
    for value, case in zip(outputs, cases):
        if fn:
            expected = json.loads(case["output"])
            try:
                ok = json.loads(value) == expected
            except (ValueError, RecursionError):
                ok = False
        else:
            ok = same_stdout(value, case["output"])
        if not ok:
            failure = "wrong_answer"
            break
        passed += 1
    return {
        "correct": passed == len(cases),
        "method": "functional" if fn else "stdin",
        "code_blocks": blocks,
        "code_sha256": sha(code.encode("utf-8", "surrogatepass")),
        "case_count": len(cases),
        "passed_before_failure": passed,
        "failure": failure,
        "failure_group": ("public" if passed < len(tests["public"]) else "private") if failure else None,
    }


def is_truncated(a):
    return a["error"] == "输出被截断" or a.get("finish_reason") == "length"


def has_text(a):
    return (a["status"] == "completed" or is_truncated(a)) and bool(a["answer"].strip())


def grade_choices(q, answer, manual):
    allowed = OPTIONS[q["benchmark"]]
    pick, method = extract_choice(answer, allowed)
    if pick is None:
        if manual is None:
            return {"review": True, "method": method}
        require(manual in [*allowed, "-"], "复核项必须为有效选项字母或 -")
        pick, method = manual, "manual"
    return {"correct": pick == q["answer"], "method": method, "prediction": pick}


def pack(cid, q, a, result):
    truncated = is_truncated(a)
    verdict = result.get("correct")
    require(type(verdict) is bool or result.get("review") or result.get("grader_error"), "判分结果缺失")
    alternate = int(verdict) if verdict is not None else None
    return {
        "client_id": cid,
        "model": a["model"],
        "question_id": q["question_id"],
        "benchmark": q["benchmark"],
        "answer_status": a["status"],
        "answer_error": a["error"],
        "truncated": truncated,
        "score": 0 if truncated else alternate,
        "score_with_truncated": alternate,
        "details": result,
    }


def grade_client(output, image, cid, questions, answers, manual):
    rows = {}
    pending_if = {}
    folder = output / cid
    for qid, q in questions.items():
        path = folder / f"{qid}.json"
        a = answers[qid]
        if path.exists() and q["benchmark"] not in OPTIONS:
            cached = read(path)
            require(cached["client_id"] == cid and cached["question_id"] == qid, "缓存记录错位")
            if not cached["details"].get("grader_error"):
                rows[qid] = cached
                continue
        if not has_text(a):
            result = {"correct": False, "method": "timeout_or_empty"}
        elif q["benchmark"] in OPTIONS:
            result = grade_choices(q, a["answer"], manual.get(f"{cid}/{qid}"))
        elif q["benchmark"] == "ifbench":
            pending_if[qid] = {
                k: q[k] for k in ("instruction", "source_id", "instruction_id_list", "kwargs")
            }
            pending_if[qid]["response"] = a["answer"]
            continue
        else:
            continue
        rows[qid] = pack(cid, q, a, result)
        save(path, rows[qid])

    if pending_if:
        try:
            result = sandbox(image, IF_WORKER, pending_if, 300)
            require(set(result) == set(pending_if), "IFBench 返回的题号不全")
        except Exception as exc:
            result = {qid: {"grader_error": f"{type(exc).__name__} {exc}"[:400]} for qid in pending_if}
        for qid, detail in result.items():
            if "grader_error" not in detail:
                require(
                    len(detail["constraints"]) == len(questions[qid]["instruction_id_list"])
                    and detail["correct"] == all(detail["constraints"]),
                    "IFBench 约束数量或结果异常",
                )
            rows[qid] = pack(cid, questions[qid], answers[qid], detail)
            save(folder / f"{qid}.json", rows[qid])

    for qid, q in questions.items():
        if qid in rows:
            continue
        require(q["benchmark"] == "livecodebench", "存在未处理的非编程题")
        print(f"  {cid}  {qid}  编程题", flush=True)
        try:
            result = grade_code(image, q, answers[qid]["answer"])
        except Exception as exc:
            result = {"grader_error": f"{type(exc).__name__} {exc}"[:400]}
        rows[qid] = pack(cid, q, answers[qid], result)
        save(folder / f"{qid}.json", rows[qid])
    return [rows[qid] for qid in questions]


def stats(rows, field):
    def accuracy(group):
        values = [r[field] for r in group]
        return None if None in values else sum(values) / len(values)

    groups = {b: [r for r in rows if r["benchmark"] == b] for b in BENCH}
    require(len(rows) == 200 and all(len(v) == 50 for v in groups.values()), "分母校验失败")
    pending = sum(r[field] is None for r in rows)
    return {
        "pending": pending,
        "rank": None,
        "correct": None if pending else sum(r[field] for r in rows),
        "exec_score": accuracy(rows),
        "by_benchmark": {b: accuracy(g) for b, g in groups.items()},
    }


def publish(output, records, data, manual):
    summary, review, errors = {}, [], []
    for cid, rows in records.items():
        summary[cid] = {
            "model": rows[0]["model"],
            "main": stats(rows, "score"),
            "with_truncated": stats(rows, "score_with_truncated"),
            "truncated": sum(r["truncated"] for r in rows),
        }
        for r in rows:
            qid = r["question_id"]
            item = r["details"]
            if item.get("review") or item.get("method") == "manual":
                key = f"{cid}/{qid}"
                manual.setdefault(key, None)
                if item.get("review"):
                    review.append(
                        {
                            "key": key,
                            "allowed": OPTIONS[r["benchmark"]],
                            "truncated": r["truncated"],
                            "answer": data[cid][qid]["answer"],
                        }
                    )
            if item.get("grader_error"):
                errors.append(
                    {
                        "client_id": cid,
                        "question_id": qid,
                        "truncated": r["truncated"],
                        "error": item["grader_error"],
                    }
                )
    for mode in ("main", "with_truncated"):
        if any(v[mode]["pending"] for v in summary.values()):
            continue
        for v in summary.values():
            v[mode]["rank"] = 1 + sum(
                other[mode]["correct"] > v[mode]["correct"] for other in summary.values()
            )

    save(output / "待复核.json", review)
    save(output / "复核选择.json", manual)
    save(output / "评分异常.json", errors)
    save(output / "评分汇总.json", summary)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "主排名",
            "客户端",
            "模型",
            *[label + "准确率" for label in LABELS],
            "正确题数/200",
            "综合得分",
            "截断数",
            "计入截断后得分",
            "计入截断后排名",
            "主成绩待定题数",
            "含截断待定题数",
        ]
    )
    for cid in sorted(summary, key=lambda c: summary[c]["main"]["rank"] or 0):
        item = summary[cid]
        main, extra = item["main"], item["with_truncated"]
        writer.writerow(
            [
                main["rank"],
                cid,
                item["model"],
                *main["by_benchmark"].values(),
                main["correct"],
                main["exec_score"],
                item["truncated"],
                extra["exec_score"],
                extra["rank"],
                main["pending"],
                extra["pending"],
            ]
        )
    write(output / "排名.csv", buffer.getvalue().encode("utf-8-sig"))
    print(f"结果目录 {output}，待复核 {len(review)} 题，评分器异常 {len(errors)} 题。")
    if review:
        print("请依据 待复核.json 在 复核选择.json 填字母，无法唯一确定填 -，再用原命令续跑。")
    if errors:
        print("请检查 评分异常.json，修复环境后用原命令续跑。")
    return 2 if errors else (3 if review else 0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="仅校验原始文件，不建目录、不启动容器")
    group.add_argument("--prepare", action="store_true", help="仅构建评分镜像，不读取实验记录")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="独立的评分结果目录")
    args = parser.parse_args()
    if args.prepare:
        image = get_image(prepare=True)
        check_environment(image)
        print("隔离环境和 IFBench 依赖检查通过", image)
        return 0
    questions, data, signature = load_data()
    if args.check:
        print("只读检查结束，未执行判分。")
        return 0

    output = (ROOT / args.output).resolve()
    require(
        not any(output.is_relative_to(path.resolve()) for path in (RAW, EXAM)),
        "不能向原始记录或试卷目录写入评分结果",
    )
    image = get_image()
    check_environment(image)
    run_info = {
        **signature,
        "image": image,
        "ifbench_commit": IF_REV,
        "ifbench_mode": "prompt-loose",
        "per_case_seconds": CASE_SECONDS,
        "denominator": 200,
        "per_benchmark": 50,
        "truncation": "主分记零，敏感性分析按原回答判定",
    }
    marker = output / "run.json"
    if marker.exists():
        require(read(marker) == run_info, "作答、试卷、脚本或镜像发生变化，请用 --output 指定新目录")
    else:
        require(not output.exists() or not any(output.iterdir()), "输出目录非空且无评分清单")
        save(marker, run_info)

    path = output / "复核选择.json"
    manual = read(path) if path.exists() else {}
    require(isinstance(manual, dict), "复核选择.json 格式应为键值对象")
    for key, value in manual.items():
        cid, _, qid = key.partition("/")
        letters = OPTIONS.get(questions.get(qid, {}).get("benchmark"))
        require(cid in CLIENTS and letters and value in [None, "-", *letters], f"无效复核项 {key}")
    records = {}
    for cid in CLIENTS:
        print(f"正在处理 {cid}", flush=True)
        records[cid] = grade_client(output, image, cid, questions, data[cid], manual)
    return publish(output, records, data, manual)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("已中断，后续使用相同命令可续跑。")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"未完成评分。{exc}")
