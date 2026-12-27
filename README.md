# Local Memory Engine (`v1.2`)

**本地部署、主模型无关的外挂长期记忆引擎** — 反“滚动摘要”失真，坚持 **原话不可变 + 关系图谱 + 溯源指针 + 双通道（F1/F2）+ P3 宿主 Fail-Closed 隐私状态机 + 微调 4B 小脑 LoRA 协同**。

> 🆕 **`v1.2` 核心更新**
> - **P3 宿主 Fail-Closed 隐私状态机**（`src/privacy_state_machine.py`）：三方权限交集拦截部分离场、身后瞟屏、设备展示、车载蓝牙/手机外放、直播录屏等复杂场景，`gate_stress`（240 题）危险误放 **`47/160 → 0/160`**，合法放行 **`100%`**；
> - **17 MB `run10` 4B 小脑 F32 LoRA 适配器**（附于 [GitHub Release `v1.2.0`](https://github.com/amxqaq212/local-memory-engine/releases/tag/v1.2.0)）：外挂现网 `Qwen3.5-4B-Q6_K.gguf`（`scale=1.0`，零显存增量、一键回滚），记忆选择准确率 **`65.2% → 91.7%`**、选错证据 **`45 → 0`**、自由生成延迟 **`-37%`**；
> - **完整复现语料与脚本包**（`run10_repro_corpus_and_scripts_v1.2.zip`）：纯合成训练/盲测语料、训练与 GGUF 转换校验脚本及多跳/同名消歧边界实验记录，随 `v1.2.0` Release 一并发布。

> 📖 **完整设计思路与实机评测白皮书**：[docs/ARCHITECTURE_AND_BENCHMARKS.md](docs/ARCHITECTURE_AND_BENCHMARKS.md)  
> 收录 48 轮单变量消融、180 轮 4K 窗口压测、8 GB RTX 4060 上 `2B / 4B / 9B` 与 `run10` LoRA 实测、27B 主模型联调、跨句多跳与同名实体消歧边界实测，以及 **6 个坦诚列出的当前上限（Open Problems）**。

---

## 为什么做这套架构？（与常见“滚动摘要 / RAG 插件”的核心区别）

| 痛点场景 | 传统“滚动摘要 + Top-K RAG” | 本架构（`local-memory-engine`） |
| :--- | :--- | :--- |
| **长期原话保真** | 几轮重摘要后细节失真、编造回忆 | `turns.user` **原话绝对不可变**，所有变更走关系边与 `source_turn_id` 溯源 |
| **只改日期/局部纠错** | 整条覆盖丢掉附带事项，或不改导致打架 | `redact` **精确局部抠词**（只划掉旧日期，保留同句里的其他安排） |
| **未核实矛盾** | 瞎挑一边或强行拼合 | `conflict` **双向成对拉出并标明冲突**，由主模型向用户核实 |
| **外人在场/投屏防社死** | 只靠 Prompt 祈祷，旧助手回复二次穿帮 | **双轨索引（仅原话）+ 传递污点继承 + 多维黏性状态机**，四通道 0 泄露 |
| **闲聊防噪与缓存复用** | 强行凑 Top-K 污染对话，动态改 `system` 炸 KV Cache | **先过滤后打分 + 背景分差门禁（允许返空）** + 单轮瞬态 F1 置当前 `user` 前部 |
| **小模型算错相对星期** | 硬上更大模型或靠微调赌概率 | **确定性中文日期解析器 + 14 天条件表**（保留 LLM 对玩笑句的语义否决权） |

---

## 核心架构速览

```mermaid
flowchart TD
    U["用户输入 + 近期对话"] --> G["前台快门控 Gate (本地 4B 小脑, think=off)"]
    G --> AG["黏性受众守卫 HardenedAudienceGuard (实体 / 投屏 / 公放状态机)"]
    AG --> R["先过滤后打分混合检索 (SQLite FTS5 + 可选 CPU BGE-small-zh + RRF)"]
    R --> F1["F1 轻量被动证据块 (单轮瞬态, 置当前 user 前部复用 KV Cache)"]
    F1 --> MAIN["任意主模型 (本地大模型 / 无状态 API)"]
    MAIN <-->|"F2 只读工具"| TOOLS["memory_get / memory_search (5态协议 + 去重 + 限流)"]
    MAIN --> COMMIT["单事务原子提交 commit_turn (turn_token + 传递污点)"]
    COMMIT -->|"异步后台"| ORG["后台慢整理 Organize (本地 4B 小脑, think=off)"]
    ORG --> WG["宿主确定性写护栏 (只读拦截 / 中文日期解析 / 最小抠词 / KV 幂等)"]
    WG --> DB[("SQLite WAL: turns / idx_user / relations / kv_prefs")]
    DB -.-> R
    DB -.-> TOOLS
```

---

## 快速上手（核心零第三方强依赖，跑通 80 项离线单测）

核心引擎（SQLite + FTS5 + P3 隐私状态机 + 全部护栏 + `SimpleCounter`）仅依赖 **Python 3.10+ 标准库**，无需 GPU 或下载任何模型即可直接跑通演示与离线单元测试：

```bash
# 1. 运行离线最小演示（不可变原话 + 局部 redact + 外人在场 denied 零泄露 + 瞬态 F1 布局）
python examples/quickstart.py

# 2. 运行全部 80 项纯离线单元测试（75 项零依赖核心 + 5 项可选 BGE 语义检索）
python -m unittest discover -s tests -v
```

### 使用 `v1.2` `run10` 17 MB LoRA 启动本地 4B 小脑（推荐）

从 [Release `v1.2.0`](https://github.com/amxqaq212/local-memory-engine/releases/tag/v1.2.0) 下载 `run10_lora_f32.gguf`（17.05 MB，SHA-256：`8e9e205a44a511d1b867c97b1704fb2ac5423780f1eea1d5a095af3a28797281`），搭配 `Qwen3.5-4B-Q6_K.gguf`（`Qwen/Qwen3.5-4B`）启动 `llama-server`（注意：`--lora` 默认 `scale=1.0`，**不要**传 `2.0`）：

```powershell
# 启动 Qwen3.5-4B-Q6_K + run10_lora_f32.gguf（内置 SHA-256 校验）
.\scripts\start_brain_server_run10.ps1 `
    -ServerExe "C:\path\to\llama-server.exe" `
    -BaseModel "C:\models\Qwen3.5-4B-Q6_K.gguf" `
    -LoraFile  "C:\models\run10_lora_f32.gguf"

# 一键回滚至原版底座（不加载 LoRA）
.\scripts\start_brain_server_run10.ps1 `
    -ServerExe "C:\path\to\llama-server.exe" `
    -BaseModel "C:\models\Qwen3.5-4B-Q6_K.gguf" `
    -DisableLora
```

### 生产接入（连接本地 `llama-server` 4B 小脑 + 可选 CPU 语义检索）

```python
from memory_brain_runner import OpenAICompatClient
from memory_orchestrator import MemoryOrchestrator, OrchestratorConfig
from memory_v2 import SimpleCounter, get_memory_tools_schema

# 1. 连接本地常驻 Qwen3.5-4B (推荐 Q6_K, think=off, 严格 JSON Schema)
brain = OpenAICompatClient(
    base_url="http://127.0.0.1:8080/v1",
    model="Qwen3.5-4B-Q6_K.gguf",
    thinking="off",
    constrained=True,
    temperature=0.0,
    seed=42,
)

# 2. 初始化编排器（主模型无关：窗口/工具表/计数器均可自由替换）
cfg = OrchestratorConfig(
    window=8192,
    reply_reserve=1024,
    tool_reserve=768,
    history_cap=1024,
    tools_schema=get_memory_tools_schema(),
    counter=SimpleCounter(),          # 或传入 Counter("/path/to/model_dir") 精确计费
    enable_semantic=False,            # 安装 torch+transformers 后可设为 True 启用本地 CPU BGE
    enable_brain_gate=True,
    enable_brain_organize=True,
    enable_sticky_audience=True,
    enable_deterministic_date=True,
)
orch = MemoryOrchestrator.open_threadsafe("memory.sqlite3", scope="user_1", brain_client=brain, config=cfg)

# 3. 三段式每轮生命周期
prepared = orch.prepare_turn(user_text="帮我查下复查改到哪天了？", recent_turns=[], sim_date="2026-06-16", session="main")
# （可选）若主模型触发 memory_get / memory_search 工具调用：
# tool_out = orch.handle_tool_call("memory_search", {"query": "复查"}, turn_token=prepared.turn_token)
# 主模型回复后异步原子提交（注意传纯 user_text，勿传包裹了 <external_memory> 的文本）：
audit = orch.commit_turn(user_text=prepared.user_text, assistant_reply="改到这周五了。", sim_date="2026-06-16", turn_token=prepared.turn_token)
```

> 若希望最大化本地推理的 KV Prefix Cache 复用率，请搭配 [examples/host_f1_adapter.py](examples/host_f1_adapter.py) 将 `<external_memory>` **瞬态**移至当前 `user` 轮前部。

---

## ⚠️ 接入前置条件与不适用警告（坦诚避坑）

为了不让使用者踩坑，以下场景**不适合直接套用本架构**：

1. **有状态服务端会话 API**：如果服务端托管对话历史且客户端无法清除上一轮消息里的 `<external_memory>`，热注入块会永久残留，既膨胀上下文，更会在受众切换时引发**私密残留泄露**。
2. **无法干净解耦“单次请求拼装”与“历史落盘”的第三方 Bot 框架**：若插件无法拦截并保持“热注入仅存在于当轮请求、落盘历史只留纯 `user_text`”，强行往用户消息里塞记忆会污染框架历史库；退而每轮改写 `system_prompt` 则会反复击穿 Prompt Cache。

本架构高度适配**完全掌控 `messages` 数组拼装与历史落盘的自建本地宿主或自管历史的无状态 HTTP 客户端**。

---

## 仓库目录结构

```text
local-memory-engine/
├── README.md
├── LICENSE                                  # MIT
├── requirements.txt                         # 核心零强依赖；精确分词与语义检索为可选依赖
├── pyproject.toml
├── docs/
│   └── ARCHITECTURE_AND_BENCHMARKS.md       # 完整设计哲学、8G 4060 实机评测、27B 联调与 6 大 Open Problems
├── src/
│   ├── memory_v2.py                         # SQLite 不可变原话库 + 关系图谱 + 溯源 KV + F2 工具执行器
│   ├── semantic_retriever.py                # 本地 CPU BGE-small-zh 预过滤语义检索 + 背景分差防噪
│   ├── date_resolver.py                     # 确定性中文日期解析 + 14天对照表 + 语义否决护栏
│   ├── privacy_state_machine.py             # v1.2 P3 宿主 Fail-Closed 5维隐私风险状态机（跨设备隔离）
│   ├── memory_brain_schema.py               # 前后台提示词、严格 JSON Schema 与 fail-closed 校验
│   ├── memory_brain_runner.py               # llama-server / OpenAI 兼容结构化推理客户端
│   └── memory_orchestrator.py               # 三段式主入口 + 多维黏性受众守卫 + P3 隐私集成 + 写护栏
├── scripts/
│   └── start_brain_server_run10.ps1         # v1.2 4B + run10 LoRA 启动脚本（含 SHA-256 校验与一键回滚）
├── examples/
│   ├── quickstart.py                        # 零 GPU 离线演示脚本
│   └── host_f1_adapter.py                   # 单轮瞬态 F1 移置与 KV Prefix Cache 适配示例
├── benchmarks/                              # 公开合成评测集（44题基准 + 12题复测 + 28题多轮隐私/日期集成）
└── tests/                                   # 80 项纯离线单元测试（75 项零依赖核心 + 5 项可选语义检索）
```

---

## 实机核心指标速览（RTX 4060 8 GB, `Qwen3.5-4B-Q6_K`）

### v1.2 核心升级对比（原版 `Q6_K` vs `run10` 17 MB LoRA + P3 宿主隐私状态机）

| 指标 | v1.1 原版 `Q6_K` 底座 | **v1.2 (`run10` LoRA + P3)** | 提升 |
|---|---:|---:|---|
| 记忆选择准确率（908 题受约束 / 自由 JSON） | `65.2%` / `64.3%` | **`91.7%` / `92.0%`** | **+26.5% / +27.6%** |
| 有据却选错证据（`Wrong` /564） | 45 次 | **0 次** | **清零** |
| 缺证据误选（`OverSel` /344） | 236 次 | **56 次** | **−76.3%** |
| 高压隐私门控危险误放（`gate_stress` /160） | 47 次 | **0 次**（合法放行 80/80） | **清零** |
| 自由生成平均延迟（`select`） | 714.7 ms | **452.0 ms**（峰值显存 4.86 GB 不变） | **快 36.8%** |

### 基础架构与端到端联调指标

- **48 轮离线消融**：违规/泄露注入 **23 → 0**，干净证据召回 **11/48 → 48/48 (100%)**，纯 CPU 混合检索 P95 **9.33 ms**；
- **180 轮长对话压测**：Token 压缩 **73.48%**，10 工具满载 4K 窗口 **0 超窗**；
- **17 道中文日期边界题**：纯 4B 47.1% → 叠加确定性日期护栏 **17/17 (100%, 0 误写)**；
- **27B 微调主模型端到端联调（原生 BF16）**：在冻结引擎 + 11 工具环境下跑通跨工具联动（`memory_get → task_add` 零幻觉）与动态隐私锁闭/秒解锁；190 题主格式（`F1-in-user`）记忆探针严重缺陷较未对齐 27B 基线下降 **-46.2%（26 → 14）**，真实持久化多轮双盲 **7 胜 0 负**；
- **80 项离线单测**：**80/80 全绿**。

## 欢迎来测炸 & 共同探索（Open Problems）

我们在 [白皮书第五、七节](docs/ARCHITECTURE_AND_BENCHMARKS.md) 坦诚列出了当前 4B 架构的真实能力上限（包括 10 万背景下跨句多跳与同名实体消歧的探索与 4B `~86.7%` 语义瓶颈），非常欢迎提 Issue、丢对抗反例或直接提 PR：
1. 超长程（5,000–50,000 轮）不篡改原话前提下的**分层情节压缩**；
2. 低频**离线睡眠期反思（Offline Consolidation）**；
3. 轻量化**条件偏好**与**实体关系图谱**；
4. 零共同关键词的深层隐喻/情绪指代召回；
5. 低显存/端侧分级路由，以及面向 IM 机器人框架（碎消息聚合 + 群聊元数据零算力隐私锁）的独立二期适配；
6. 公农历历法冲突与过期时效推理，以及主模型在精确 KV 路由与 `error` 重试上的熔断优化。
