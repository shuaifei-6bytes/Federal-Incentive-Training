# 服务器初始化能力评估

服务器使用同一模型、提示词和 100 道 SpreadsheetBench 验证题。先以空白 Skill 作答，再依次加载每个客户端的最终 Skill。各题使用独立上下文，不在验证过程中反思、改写或聚合 Skill。10 个客户端共形成 1,100 条作答记录。

## 离线运行

在项目根目录执行。环境同客户端评估，需安装 PyYAML、openpyxl、httpx。仅当操作中涉及公式重算时需要 LibreOffice 的 soffice。

```powershell
& 'D:\AI\anaconda\python.exe' -m src.client.assessment
```

从输出中找到本次生成的目录，用实际时间替换下面的 `<实验时间>`。也可直接选用已有的完整模拟批次。

```powershell
& 'D:\AI\anaconda\python.exe' -m src.server.assessment --skills-dir 'records/simulations/assessment/skills/assessment_skills/<实验时间>'
```

默认不读取密钥。离线作答器对所有组执行固定操作，真实打开、修改和判分工作簿。各组结果相同时所有分数为 0，`discriminative` 为 false。这些结果只验证流程。下列测试另用按题意编写的模拟操作验证答对、退步和得分差异。

```powershell
& 'D:\AI\anaconda\python.exe' -m pytest -q tests/server/test_assessment.py
& 'D:\AI\anaconda\python.exe' scripts/准备买方反思数据.py --check
```

## 真实评估与配置

只有显式指定 `--live` 才会读取服务器密钥并向模型服务发送作答请求，可能产生费用。该模式使用 `skills/assessment_skills/<实验时间>` 下的真实 Skill，拒绝示例、模拟或未完成的提交。每个客户端目录需要 `skill.md` 和 `token_usage.json`，名单和模型必须匹配客户端配置。

- `configs/assessment.yaml` 的 `server_assessment` 指定服务器配置、作答题、判分题、提示词、并发数和额外重试次数。沿用客户端评估的请求时限、重算时限、预览字符数和作答 token 上限。
- `configs/server/server_config.yaml` 指定评测模型。所有组使用同一配置，默认温度为 0。密钥优先从环境变量读取，其次从项目根目录的 `.env` 读取。
- `configs/clients/client_config.yaml` 可给每个客户端填写数值型 `exec_score`。缺省时记录为 null。此项不由验证集准确率推算。
- 只向作答模型提供题面、初始工作表预览、目标区域、可用函数和 Skill。标准工作簿只用于判分和文件一致性检查。第 69 题已换为 359-21。第 76 题按题面在作答副本中补建 Sheet2。

## 计分和续评

每题的变化量为加载 Skill 后的 0/1 得分减去基准得分。若 M 份 Skill 中有 k 份改变了该题的对错，权重为 `sqrt((M + 1 - k) / (M * k))`。k 为 0 时权重为 0。每个客户端的 `raw_score` 为各题加权变化量之和除以全部题目权重之和，负值截为 0 得到 `reflect_score`。权重总和为 0 时所有反思分数为 0，同时标记本次验证无区分度。

模型输出的非法表格操作计为答错。请求、重算、判分失败记为缺失，默认每题再试一次。组内仍有缺失时停止，不计算新分数。按原命令重跑会复用已完成的记录，继续处理失败或未作答的题。模型、提示词、作答参数、题库和 Skill 的指纹需要与原记录一致。可用 `--output-root` 指向新的根目录开启独立实验。

## 输出和训练接口

离线结果在 `records/simulations/assessment/scores/<实验时间>/`，真实结果在 `records/assessment/scores/<实验时间>/`。

| 文件 | 内容 |
|---|---|
| `run.json` | 模型、作答参数和输入文件指纹 |
| `baseline/<题号>.json`、`<客户端>/<题号>.json` | 本题最终作答、对错、错误原因、累计尝试次数和 token 用量 |
| `<组名>/<题号>/output.xlsx` | 成功执行表格操作后的工作簿 |
| `question_weights.json` | 基准得分、每端的变化量、k 和权重 |
| `scores.json` | 基准准确率、区分度、每端的准确率、改善与退步题数、执行和反思能力 |
| `token_usage.json` | 分组和总调用次数、输入、缓存及输出 token 数 |

独立评估不会启动联邦训练。训练入口登记好 `Server.clients` 后，可用 `from src.server.assessment import load_scores` 和 `load_scores(server, scores_path)` 导入真实的 `scores.json`，其中 `scores_path` 为 Path。导入前校验全体客户端和模型，拒绝模拟结果。未提供执行能力时保留服务器已有的执行分数。
