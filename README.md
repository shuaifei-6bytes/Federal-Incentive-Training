# Federal Incentive Training

面向联邦 Agent Skill 训练的实验代码。客户端在不更新模型权重的前提下，通过本地训练、反思和技能补丁参与联邦流程；服务器按预算、质量报价和客户端选择规则组织多轮训练。

## 项目内容

- `src/`：客户端训练、反思、补丁、服务器聚合、激励与拍卖逻辑
- `scripts/`：数据准备、能力评估、Skill 训练与测评脚本
- `configs/`：客户端、服务器、评估和激励配置
- `prompts/`：做题、反思、验证、聚合和改写提示词
- `tests/`：离线测试
- `dataset/`：BIRD 数据划分、清单和下载说明
- `docs/`：训练流程图

## 环境要求

- Python 3.12 或更高版本
- 依赖见 `requirements.txt`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

真实模型调用前，在 `.env` 中填写对应密钥。不要把 `.env` 提交到 Git。

## 快速开始

先做离线检查，不调用模型：

```bash
python main.py --check
```

运行离线模拟：

```bash
python main.py
```

按预算运行激励训练：

```bash
python main.py --incentive
```

真实模型调用：

```bash
python main.py --incentive --live
```

真实调用可能产生费用。模型、推理强度、输出上限和重试策略以 `configs/` 及脚本中的实际生效值为准。

## 数据

仓库只包含小型题目划分、清单和校验文件，不包含大型 SQLite 数据库。

```bash
python scripts/下载数据.py
python scripts/划分数据.py --check
python scripts/验证数据.py
```

详细说明见 `dataset/使用说明.md`。BIRD 原数据遵循 CC-BY-SA 4.0，使用时请保留来源署名。

## 测试

```bash
python -m pytest -q
```

涉及 Excel 评估的测试需要 `dataset/buyer` 数据。仓库不包含这部分大型数据，缺少时会自动跳过。

## 目录约定

- 实验产物写入 `records/` 和 `experiment/`，这两个目录不随仓库发布
- 模型密钥只放 `.env` 或环境变量
- 新增实验脚本放在 `scripts/`，文件名使用中文
- 主流程代码放在 `src/`

## 许可证

项目代码采用 MIT License，见 `LICENSE`。第三方数据集遵循其原始许可证。
