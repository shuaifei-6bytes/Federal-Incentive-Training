"""正式训练与评估共用请求格式、错误脱敏和用量解析。仅显式正式运行时装配。"""

from pathlib import Path
from types import SimpleNamespace
import os

from src.client.assessment.model import ChatModel
from src.client.client import Client
from src.common.skill_tokens import build_token_counter as build_token_counter


class TrainingGateway:
    """客户端传 Client，聚合与改写传服务器模型配置。"""

    def __init__(self, specs: list[dict], timeout: float, env_path: Path):
        from dotenv import dotenv_values

        env = dotenv_values(env_path, interpolate=False) if env_path.is_file() else {}
        self.models = {}
        for spec in specs:
            name = spec["api_key_env"]
            key = os.environ.get(name) or env.get(name)
            if not key:
                raise ValueError(f"未配置模型所需环境变量 {name}")
            self.models[name] = ChatModel(key, timeout)

    def chat(self, target: Client | dict, messages, max_tokens):
        config = target.client_model if isinstance(target, Client) else target
        model = self.models[config["api_key_env"]]
        return model.chat(
            SimpleNamespace(client_model=config),
            messages,
            max_tokens,
            model.request_timeout,
        )
