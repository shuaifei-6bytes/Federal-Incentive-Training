# 客户端初始 Skill 评估

在项目根目录运行。依赖 Python 3.10 及以上、PyYAML、openpyxl、httpx、python-dotenv 和 tiktoken。公式重算需要在 PATH 中提供 LibreOffice 的 soffice。下面的 PowerShell 示例使用本机已验证的 Anaconda 解释器。

## 离线检查

```powershell
& 'D:\AI\anaconda\python.exe' -m src.client.assessment --clients client_1
& 'D:\AI\anaconda\python.exe' -m src.client.assessment
```

省略 `--clients` 时并发运行配置中的全部客户端。默认模式用固定操作填写工作簿，使用模拟 Skill 走通流程。它不读取密钥，输出在 `records/simulations/assessment/`，其中的判分结果不能用于实验。

## 真实评估

```powershell
& 'D:\AI\anaconda\python.exe' -m src.client.assessment --live --clients client_1
```

`--live` 会向各客户端配置的模型服务发送题面、初始工作表样本、当前 Skill 或本批作答记录，并可能产生费用。密钥按 `configs/clients/client_config.yaml` 的 `api_key_env` 读取，环境变量优先，其次为项目根目录的 `.env`。不加载买方验证题和 SQL 数据。

每个客户端从空白 v0 开始，按原顺序每 5 题反思一次，共 20 题、4 批。模型根据本批记录、首版 Skill 和上一版 Skill 生成完整的新版 Skill。程序不检查、不合并、不去重，也不限制条数和长度，只把模型输出原样保存为 v1、v2、v3 和最终 skill.md。

模型收到题面、目标区域、对错、判分反馈、操作错误、调用错误、判分器错误和作答轨迹。最后一次作答的轨迹超过 4096 字符时只发首尾各 2048 字符。若发生重答，首次错误和最多 1024 字符的轨迹通过 `prior_attempts` 送入反思。即使第二次答对，首次重复生成、截断、格式或操作错误仍可作为参考。纯服务故障和判分器故障不能直接当作解题错误。

提示词要求模型自行去重，累计最多 10 条，全文不超过 2000 token。这些是给模型的写作要求，程序不强制执行，只原样保存。没有新依据时沿用已有规则；尚无规则可用时提示模型只输出标题，避免空回复。

客户端与服务器作答共用 `configs/assessment.yaml` 的 `server_assessment.work_prompt`，默认指向 `prompts/client/assessment/work.md`。反思提示词为 `prompts/client/assessment/reflect.md`。每次成功反思和最终汇总均通过 `src/common/skill_tokens.py` 按 `o200k_base` 记录正文长度与超限标记。表格反思阶段保留原本的保存行为，不自动压缩或因超限拒绝发布。模型调用用量单独记录。

`configs/assessment.yaml` 中的 `time_limit` 为每个客户端的总时限，单位为秒。默认未设总时限，可用 `--time-limit` 覆盖。单题调用失败或判分器异常会记录原因并继续。反思调度器对超时保留两次跨批共享重试。反思请求失败、超时次数用尽或超过总时限时，本端标记为未完成，保留中间记录。

## 客户端单题预算

仅对真实的 20 题客户端反思训练生效。外层脚本与内层代码使用相同的 1536 token、120 秒限制。反思、服务器测评、无 Skill 独立测评及正式 SQL 任务沿用各自的参数。

| 项目 | 上限 |
|---|---|
| 单次作答 | 1536 token，目标 800 token，单次请求 60 秒 |
| 每题 | 两次请求合计最多申请 3072 token，含重试与重算共用 120 秒 |
| 连续无参数同名函数嵌套 | 16 层，第 17 层中止 |
| 同一公式中的重复长片段 | 去除空白、忽略大小写后，24 至 128 字符的含函数与运算符或分隔符的片段连续出现 4 次时中止 |

做题采用流式请求，只检查可见正文。非 JSON 开头、重复公式会提前关闭响应流。若网关直接返回整包 JSON，收到完整响应后检查。输出异常或操作无效时，第二次请求附加对应的修复提示，从原工作簿重新作答。超时、网络异常、限流和服务端错误也共用这一次机会。正常判错、判分器异常和认证失败不重答。到期后不再发请求，逾期判分不计正确。

逐题 JSON 的 `attempts` 保存每次可见轨迹、纠错提示、状态、用量及耗时。顶层结果来自最后一次尝试，用量汇总两次。`summary.json` 中的 `work_policy` 与 `question_time_limit` 为客户端实际限制，外层脚本的运行清单记录传入值。提前断流或超时可能收不到供应商的最终用量，仍计调用次数，累计已返回的用量，并在 `work_calls_without_full_usage` 中标记缺失次数。存在缺失时不能将累计 token 视为完整账单。

## 作答与判分

- 作答端只读取 `inputs.jsonl` 和对应的 `init.xlsx`。按表分配样本字符预算，过长的工作表展示首尾行并标记截断。模型可引用原工作表中未展示的行。
- 只允许在目标区域填写值、二维数组或受限的 Excel 公式。公式按相对引用填充，交由 LibreOffice 重算。不能执行任意脚本或宏。
- 判分器根据 `train.jsonl` 的题号和区域，逐格比较输出与标准工作簿。数值比较保留四位小数，字符串去除首尾空白，公式错误记错。所有目标格匹配才算答对。标准工作簿及答案不会传给反思模型。
- 客户端反思训练启用 `cell_feedback=True`，在 `feedback` 中列出工作表、错格坐标和错误类型。同列相邻的同类错格合并为区间，缺少工作表时标明受影响的目标区域。公式错误码来自作答结果。反馈不含标准值、标准公式或差值。模型只用坐标定位错误，写入 Skill 时需去掉题目特有的信息。服务器验证保留原来的汇总反馈。

## 产物

- `skills/assessment_skills/<实验时间>/<客户端>/` 包含 v0 到 v3、token_usage.json 和最终版本 skill.md。只有 4 次反思均成功才写出 skill.md。
- `records/assessment/<实验时间>/<客户端>/` 包含逐题 JSON、成功执行后的 `<题号>/output.xlsx`、每次反思的记录和 summary.json。每份 `reflection_*.json` 的 `skill_text` 保存模型返回的完整 Skill 正文，v1 到 v3 同时保存为独立文件。
- `--output-root` 可以替换输出的根目录。评估使用独立的客户端状态，不修改正式联邦训练的版本和补丁。服务器验证集评分由后续流程完成。
