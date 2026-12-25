"""所有客户端和服务器共用的 Skill 正文计量。可用 python -m src.common.skill_tokens 文件.md 复核。"""

import argparse
import json
import os
from functools import cache
from pathlib import Path


SKILL_ENCODING = "o200k_base"
SKILL_TOKEN_BASIS = f"tiktoken:{SKILL_ENCODING}:ordinary:v1"
SKILL_TARGET_TOKENS = 1500
SKILL_MAX_TOKENS = 2000


def normalize_skill(text: str) -> str:
    """对齐 UTF-8 文件与模型回复。保留正文内部的 Markdown、缩进和空行。"""
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()


@cache
def _encoder():
    import tiktoken

    # Windows 和 WSL 可以共用项目下预置的词表。尊重用户显式设置的缓存路径。
    local = Path(__file__).resolve().parents[2] / ".cache/tiktoken"
    if local.is_dir() and "DATA_GYM_CACHE_DIR" not in os.environ:
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(local))
    try:
        return tiktoken.get_encoding(SKILL_ENCODING)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"无法加载 {SKILL_ENCODING}，请检查 tiktoken 词表或 TIKTOKEN_CACHE_DIR"
        ) from exc


def count_skill_tokens(text: str) -> int:
    """只测量完整可见正文。特殊符号按普通文本处理，不接收模型用量。"""
    return len(_encoder().encode_ordinary(normalize_skill(text)))


def build_token_counter(encoding: str = SKILL_ENCODING):
    """兼容原调用入口，避免旧配置在同一实验中引入第二种长度单位。"""
    if encoding != SKILL_ENCODING:
        raise ValueError(f"项目统一使用 {SKILL_ENCODING}，请更新 token_encoding={encoding!r}")
    return count_skill_tokens


def skill_token_record(text: str, limit: int = SKILL_MAX_TOKENS) -> dict:
    """可直接写入反思记录或汇总，等于上限时合规。"""
    tokens = count_skill_tokens(text)
    return {
        "skill_tokens": tokens,
        "skill_token_basis": SKILL_TOKEN_BASIS,
        "skill_token_limit": limit,
        "skill_over_limit": tokens > limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="UTF-8 Markdown 文件")
    for path in parser.parse_args().files:
        info = skill_token_record(path.read_text(encoding="utf-8"))
        print(json.dumps({"file": str(path), **info}, ensure_ascii=False))


if __name__ == "__main__":
    main()
