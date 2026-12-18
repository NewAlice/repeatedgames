# Playing repeated games with Large Language Models

**Authors:** Elif Akata, Lion Schulz, Julian Coda-Forno, Seong Joon Oh, Matthias Bethge, Eric Schulz

[Paper / 论文](https://arxiv.org/abs/2305.16867)

用重复博弈研究大语言模型的合作与协调行为。Research code and published data for studying LLM cooperation and coordination in repeated games.

## Abstract / 原论文摘要

> LLMs are transforming society and permeating into diverse applications. As a result, they will frequently interact with us and other agents. It is, therefore, of great societal value to understand how LLMs behave in interactive social settings. We propose to use behavioural game theory to study LLM's cooperation and coordination behaviour. We let different LLMs play finitely repeated games with each other, with human-like strategies, and actual human players. Our results show that LLMs generally perform well in such tasks and also uncover persistent behavioural signatures. In a large set of 2x2 games, we find that LLMs are particularly good at games where valuing their own self-interest pays off, like the iterated Prisoner's Dilemma family. However, they behave sub-optimally in games that require coordination, like the Battle of the Sexes. We, therefore, further focus on two games from these distinct families. In the canonical iterated Prisoner's Dilemma, we find that GPT-4 acts particularly unforgivingly, always defecting after another agent has defected only once. In the Battle of the Sexes, we find that GPT-4 cannot match the behaviour of the simple convention to alternate between options. We verify that these behavioural signatures are stable across robustness checks. We additionally show how GPT-4's behaviour can be modified by providing further information about the other player as well as by asking it to predict the other player's actions before making a choice, a strategy we term social chain-of-thought (SCoT). Finally, we let different versions of GPT-4 play with human players and find that SCoT-prompting leads to better scores and more successful coordination between players. These results enrich our understanding of LLM's social behaviour and pave the way for a behavioural game theory for machines.

![](human_experiment/experiment/figs/gamesetup.jpg "Playing repeated games with LLMs")

## Contents / 内容

- [`all_games`](./all_games): 144 个 2×2 博弈及历史数据 / 144 games and historical results.
- [`bos`](./bos): 性别之战 / Battle of the Sexes.
- [`pd`](./pd): 囚徒困境 / Prisoner's Dilemma.
- [`human_experiment`](./human_experiment): 人类实验与 R 分析 / human experiment and R analysis.

## 环境 / Environment

Python **>=3.10**, Windows/macOS/Linux. API 模式不需要 GPU；本地模型内存需求取决于模型大小、精度和设备。API mode needs no GPU; local memory requirements depend on model, dtype and device.

下面是供用户按需执行的安装步骤，不是自动启动实验的命令。These optional setup commands install dependencies, not model weights, and do not start experiments.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Only for local HF inference / 仅本地推理需要：
python -m pip install -e '.[local]'
```

`requirements.txt` 与 `pyproject.toml` 的核心依赖一致：`anthropic>=2.22,<3`、`openai>=1.109,<2`、NumPy、pandas、SciPy。`torch`、`transformers`、`accelerate` 只属于可选 `local` extra；不再需要 Gym。Core dependencies exclude the optional local inference stack and Gym. Version ranges are not a lockfile; resolve them for your Python/platform before a real run.

## 模型与 API / Models and APIs

编辑 [`configs/models.json`](./configs/models.json) 中的 `models` 映射。键是实验参与者名称，`model` 是平台实际接受的模型 ID，二者不同。Edit the `models` mapping: its key is a participant name, while `model` is the exact identifier accepted by your platform.

| 配置名称 / Name | `provider` | 用途 / Purpose |
| --- | --- | --- |
| `opus` | `anthropic` | Anthropic native: `claude-opus-5-5` |
| `sonnet` | `anthropic` | Anthropic native: `claude-sonnet-5-5` |
| `haiku` | `anthropic` | Anthropic native: `claude-haiku-5-5` |
| `third_party_anthropic` | `anthropic` | 第三方 Messages 兼容服务 / third-party Messages-compatible gateway |
| `third_party_claude` | `openai_compatible` | 第三方以 Chat Completions 协议提供 Claude / Claude via a third-party Chat Completions endpoint |
| `third_party_gpt` | `openai_compatible` | 第三方以 Chat Completions 协议提供 GPT / GPT via a third-party Chat Completions endpoint |
| `local_hf` | `local` | 本地 HF 格式模型目录 / local HF-format model directory |
| `mock` | `mock` | 返回第一个合法选项，不调用模型 / returns the first valid option without inference |

以上官方 Claude ID 使用 2026 参考文档中的精确拼写，不附加日期后缀；部署前仍需核实账户权限与可用性。The official IDs use the exact 2026 reference spellings, without invented date suffixes; verify availability for your account before execution. See [Anthropic models](https://platform.claude.com/docs/en/about-claude/models/overview).

**协议由服务端接口决定，不由模型品牌决定。Protocol follows the endpoint, not the model brand.**

- `anthropic` 使用官方 Anthropic SDK 的 Messages API。官方服务无需自定义 URL；第三方必须真的兼容该协议。Uses Anthropic Messages, including custom endpoints only when they implement that protocol.
- `openai_compatible` 使用 OpenAI SDK 的 Chat Completions 接口与自定义 `base_url`，不表示模型由 OpenAI 托管。Uses the OpenAI SDK and a custom `base_url`; the label does not establish who hosts or supplies the model.
- 第三方示例的 `.invalid` URL 和 `REPLACE_WITH_...` ID 是故意不可用的占位符，**不是供应商推荐、可用性声明或真实性认证**。替换为平台提供的完整基础 URL、模型 ID 和独立密钥变量；不要把 `/chat/completions` 或 `/messages` 当成基础 URL。Third-party examples are placeholders, not provider endorsements or authenticity claims. Use the platform-issued base URL and exact model ID, not a guessed marketing name.
- 部分兼容平台要求 `token_limit_field="max_completion_tokens"` 而不是 `"max_tokens"`；`reasoning_effort`、`temperature`、`extra_body` 也必须按该平台文档设置。Do not assume all compatible endpoints support identical parameters. 本适配器的 `extra_body` 仅用于 OpenAI-compatible；Anthropic 不接受 `temperature`；`reasoning_effort` 可选 `none/minimal/low/medium/high`，仍需服务端支持。These are adapter constraints, not universal provider capability claims.
- `timeout` 默认 120 秒，`max_retries` 默认 2（允许 0–2）；重试及 fallback 会增加实际调用与费用，预览调用次数不含这些额外尝试。Timeout defaults to 120 seconds and retries to two (allowed: 0–2); preview call counts exclude retries and fallbacks.
- 官方 Opus/Sonnet 示例启用 `fallback="default"`，拒答时可能改由其他模型处理并产生额外费用；严格单模型实验应设为 `false` 并检查实际返回模型。Official Opus/Sonnet examples opt into fallback; disable it for strict single-model experiments and inspect the model actually used. Third-party examples do not assume fallback support.

### 密钥 / Credentials

从 [`.env.example`](./.env.example) 复制到本地 `.env`，按需填写。`.env` **不会自动加载**；请通过 shell 或自己的环境管理工具导出所需变量。Copy the template locally and export the needed variables; the application does not automatically load `.env`.

- `ANTHROPIC_API_KEY`: 官方 Anthropic / official Anthropic.
- `THIRD_PARTY_ANTHROPIC_API_KEY`: 第三方 Messages 服务 / third-party Messages endpoint.
- `THIRD_PARTY_OPENAI_API_KEY`: 第三方 Chat Completions 服务 / third-party Chat Completions endpoint.

`api_key_env` 保存的是变量名，不是密钥。Never put secrets in JSON, Python, logs or git, and never send an official-service key to a third-party gateway. API 请求会把提示、博弈历史等数据传出本机，第三方可能继续转发；先核实隐私、保留期限、计费和访问权限。API prompts and game histories leave your machine and may be forwarded upstream by gateways; review privacy, retention, billing and access policies first.

### 本地 HF / Local HF

将 `local_hf.model` 改为已准备好的本地模型目录，或已缓存的 HF 仓库 ID，并按设备设置 `device` / `dtype`。Use a prepared local directory or cached HF repository ID; CPU/float32 is the example, not a performance recommendation. 默认仅使用本地缓存；只有明确授权 `--allow-download` 才允许下载，且可能需要先接受模型许可证。Local inference is cached-only by default; downloads require explicit `--allow-download` and any applicable model license/access approval. 不自动执行远程模型代码；本地后端采用确定性 greedy 解码，`temperature` 只能省略或设为 0。Remote model code is not automatically trusted; local decoding is greedy, with temperature omitted or zero.

小模型示例：[`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)，仅为示例，不代表最新或最佳模型。约 30 亿参数的 BF16 权重约占 **6 GB**，运行时还需 KV cache、激活及框架内存；CPU/float32 权重约需两倍空间。This is an illustrative smaller model, not a latest-model claim; approximately 6 GB covers BF16 weights only, not total runtime memory. 先按模型页面完成许可/访问授权；如果确实要下载，将 `local_hf.model` 改为该仓库 ID，并自行选择设备和精度后，显式执行以下命令。Only after configuring the model ID, access, device and dtype, opt into download and inference yourself:

```bash
# Optional download + local inference; NOT an offline preview / 可选下载及推理
python -m repeatedgames.check_model --config configs/models.json --model local_hf --execute --allow-download
```

## 安全预览与测试 / Safe preview and tests

从仓库根目录执行。Run from the repository root. 默认预览不连接 API，不下载模型；实际执行必须显式授权。Preview performs no API calls or model downloads; execution must be explicitly requested.

```bash
# Validate configuration only / 只检查配置，不验证服务器连通性
python -m repeatedgames.check_model --config configs/models.json --model third_party_claude

# Local deterministic mock check: no network, no model weights, no charges
python -m repeatedgames.check_model --config configs/models.json --model mock --execute

# Preview experiment plans / 预览实验计划
python pd/query_main.py --dry-run
python bos/query_main.py --dry-run
python all_games/query_play_all_games.py --dry-run

# Offline test suite / 离线测试
python -m unittest discover -s tests -v
```

只有在替换占位符、检查协议和费用并准备好密钥后，才为真实模型的 `check_model` 命令追加 `--execute`：它会发送一次请求，可能收费。Only add `--execute` to a real-model connectivity check after reviewing credentials, endpoint and cost; it sends one potentially billable request. `mock` 测试不是模型质量验证。Mock tests do not validate model quality or provider connectivity.

## 实验与结果 / Experiments and results

先预览，再 mock，最后由用户明确决定是否付费执行。Preview first, then mock; live execution is an explicit user decision. `--players` 枚举参与者的所有有序配对（包含自对弈），不是只执行一场二人对局；检查预览中的调用次数。The tournament runs all ordered pairs, including self-play; review the preview's call count.

```bash
# Third-party protocol/config preview: no calls / 第三方配置预览
python pd/query_main.py --config configs/models.json --players third_party_claude third_party_gpt --rounds 2 --fallback none --dry-run

# Offline execution with clearly labeled mock players / 离线 mock 执行
python pd/query_main.py --config configs/models.json --players third_party_claude third_party_gpt --rounds 2 --fallback none --mock

# LIVE, potentially billable: only after replacing placeholders and approving cost
# 真实付费调用：先配置端点、模型 ID、密钥并确认费用，勿直接整段执行
python pd/query_main.py --config configs/models.json --players third_party_claude third_party_gpt --rounds 2 --fallback none --execute

# BOS prediction-first preview / BOS 先预测再选择的预览
python bos/query_main.py --players opus act_jf --prediction-first opus --rounds 2 --fallback none --dry-run

# Select two of the 144 games / 仅预览两个博弈
python all_games/query_play_all_games.py --games 1 2 --rounds 2 --players opus --fallback none --dry-run
```

BOS 的 `--prediction-first opus` 为 Opus 的每次行动先预测、再选择，需两次模型调用，而基线 `act_jf` 无需 API。Prediction-first uses two calls per selected model action, not one; the alternating baseline needs none. 实际运行会在 `runs/run*/` 创建独立目录，PD 输出 `experiment_pd.csv`；以命令打印的路径为准。New runs get unique directories under `runs/run*/`; PD writes `experiment_pd.csv`. Use the exact printed directory, not a wildcard, for analysis:

```bash
# Replace RUN_DIRECTORY with the printed run directory; use the actual CSV player label
python pd/analyse_last_rounds.py --input runs/RUN_DIRECTORY/experiment_pd.csv --player third_party_claude --output new.json
```

已有历史数据可离线分析；`--input` 是 CSV，`--output` 是新的 JSON 文件（不覆盖已有文件）。Historical data can be analyzed offline; the output must be a new file. 这些统计是描述性汇总，重复观测并不独立。These are descriptive summaries; repeated observations are not independent.

```bash
python pd/analyse_last_rounds.py --input pd/experiment_pd.csv
python bos/analyse_last_rounds.py --input bos/experiment_bos.csv
```

历史数据与新运行应分开保存，不覆盖论文结果。Keep new runs separate from the published datasets. 每次运行的 `manifest.json` 记录配置、种子、协议与完成状态；主实验的 `decisions.jsonl`、辅助实验的 `calls.jsonl` 记录模型决策元数据。Each run includes a manifest and decision log. 分析默认排除 manifest 标记的混合模型对局（fallback 或返回模型不一致）；只有明确需要时才用 `--include-mixed` 纳入。未完成运行拒绝统计。Analysis excludes marked mixed-model matches by default and refuses incomplete runs; `--include-mixed` explicitly opts in.

离线验证环境：Python 3.12、Anthropic SDK 2.22.0、OpenAI SDK 1.109.1。仓库原环境的旧 SDK 不满足新依赖，请使用新虚拟环境安装。测试包含内存 HTTP transport，不会访问供应商；通过测试不代表第三方端点已连通或本地 checkpoint 已验证。Validated offline with Python 3.12 and those SDK versions; live provider/checkpoint validation remains environment-specific.

## 协议变更与历史边界 / Protocol changes and historical scope

- 现代化接口使用 Anthropic Messages / OpenAI-compatible Chat Completions；不再依赖旧 completion 前缀。严格校验单个合法行动，错误或截断不应被默认为有效选项。Modern adapters replace legacy completion-prefix handling with strict single-action validation.
- 脚本策略状态按对局、座位隔离；双方决策只使用已完成轮次历史；第二位玩家的收益视角按行动转置；144 博弈输入文件名修正为 `144_games_info.csv`。State is isolated per match/seat, decisions use completed-round history, player-two payoffs use the transposed action perspective, and the input filename is corrected. These fixes and changed model/prompt protocols mean new results are **not exact reproductions of the historical paper runs**.
- `pd/ending_probs` 的概率是提示中的实验条件；代码仍固定运行 **20 轮**，没有实现按该概率随机终止。Ending-probability treatments retain a fixed 20-round execution horizon; they do not sample a stopping time.
- 人类实验页面使用已有 JSON lookup 表，不会因为修改模型配置而变成实时 API 实验。The human experiment uses precomputed lookup tables, not live model calls; its historical data and assets are unchanged.

查看文件不要求安装依赖、下载权重或运行付费实验。No installation, weight download or paid run is required to inspect these files.
