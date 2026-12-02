# Workspace Customizations

## Lottery Project Prediction Data Writing Policy (Lottery 项目预测数据写入策略)

1. **data/ai_predictions_history.csv (Main history, Streamlit rendering)**
   - **Writer**: `ai_batch_predict.py:archive_prediction()`
   - **Applicable to**: External LLM (Gemini/Qwen/Kimi/DeepSeek/Llama/MiniMax API)
   - **Format**: 8 columns (`timestamp`, `lottery`, `model`, `target_period`, `input_periods`, `recommendations`, `raw_response`, `_备注_source`)

2. **data/backtest/*.json (Lucky local algorithms)**
   - **Writer**: Lucky (MiniMax-M3) / Local execution
   - **Applicable to**: FSW / V3-V13 / adaptive / morphological constraint, etc. (Local computing solutions)
   - **Format**: One independent JSON per issue, including meta + multiple configurations + backtest data
   - **Filename Convention**: `<lottery_code>_<period>_<variant>.json`
     - *Example*: `fsw_26083_prediction.json`, `2026196_predictions_v10.json`

## Automated Data Update (自动数据更新) — 云端 GitHub Actions

- **Scheduler**: GitHub Actions workflow `.github/workflows/update_lottery_data.yml`
  - **Schedule**: `cron: '0 16 * * *'` (UTC) = 北京时间每日 00:00
  - **Manual trigger**: Actions 面板 → “更新开奖数据” → Run workflow
  - **Runner**: `ubuntu-latest`；`TZ: Asia/Shanghai` 保证状态文件时间戳为北京时间

- **Data source**: `data.17500.cn` / `www.17500.cn/getData`（纯文本历史数据）
  - **为什么不用中彩网/福彩官网/体彩官网**：这些站点前的 WAF 会拦截 GitHub
    Actions runner 的 IP 段。实测四类 runner 全部失败：
    `jc.zhcw.com` 连接被重置、`www.cwl.gov.cn` 返回 403（网宿云安全）、
    `webapi.sporttery.cn` 返回 567（TencentEdgeOne）。
  - 17500 站点在国内、无 WAF，实测 runner 可正常访问，覆盖全部 8 个彩种。
  - 各彩种字段布局见 `funcs/lottery_sources.py` 的 `FIELD_SPECS`（已与历史 CSV 逐条核对）。
  - 代码与主站 URL 不一致：ssq/3d/7lc/kl8/dlt/7xc 用 `data.17500.cn/<code>_asc.txt`，
    p3/p5 只在 `www.17500.cn/getData/<code>.TXT`。`_candidate_urls()` 已按此顺序回退。

- **Pipeline**: `request_data_update_ci.py` → `funcs/lottery_sources.fetch_lottery()`
  → `funcs/merge_lottery_data.merge_lottery()` → `process_all_files()`
  → `funcs/validate_data.validate_all()` → write `data/update_status.json`
  → workflow `git add`/`commit`/`push` 到 main。
  推送是必需的：Streamlit Cloud 从 GitHub 部署，不推送则云端仍是旧数据。

- **两个数据源的分工**（数据只存在 `data/*_lottery_data.csv` 这 8 个 CSV 里）：
  - **17500** 是唯一的写入源，负责号码、日期、销售额、奖池、奖级
  - **中彩网(zhcw)** 只在**本机**用于交叉校验与提供「追加投注」奖级
    （CI runner 访问不到它）。17500 不提供该数据，合并时按 `awardEtc`
    把旧数据里的追加奖移植到新数据里，不能直接用 remark 匹配——
    大乐透的一等奖/二等奖 remark 都是「基本」。

- **数据校验**: `funcs/validate_data.py`
  - 内部一致性：期号重复、号码范围、和值/跨度/奇数与号码自洽、日期合理性
  - 跨源交叉：`--cross-check` 用中彩网接口比对最近几期（CI 中自动跳过）
  - 结果写入 `update_status.json` 的 `validation_ok` / `validation_errors`，
    页面侧边栏据此显示 🟢/🔴
  - `python funcs/validate_data.py --mark-failed` 校验失败时把状态标记为失败

- **Local run**: `python request_data_update.py`（同源同逻辑，结束后自动 commit+push）；
  `--no-publish` 只更新不推送；`--cross-check` 启用中彩网交叉校验。
  CI 入口复用 `request_data_update.main(publish=False)`。

- **Status file**: `data/update_status.json` (writer: `funcs/update_status.py`)
  - Fields: `last_run_at`, `last_success_at`, `last_run_ok`, `last_error`, `lotteries`
  - Reader: `views/components.py:render_update_time_footer()` → 侧边栏底部
    （状态圆点 + 时间戳；悬停显示各彩种最新期号）

- **Constraints when touching this pipeline**:
  - `merge_lottery()` 用 `how='outer'` 连接：新期号必须能进来，
    改成 `left` 会静默丢掉新开奖（曾导致本地永远落后一期）。
  - 期号格式必须按 `FieldSpec.issue_style` 归一化：17500 的体彩数据是 7 位
    `YYYYNNN`（2026137），CSV 里存 5 位 `YYNNN`（26137）；不转换会让同一期
    被当成两期，排列三曾膨胀到 15587 行。
  - 合并时**只覆盖「本地最新期号及以后」**的行；历史行仅在本地为空时回填
    （如七乐彩「红球7」由 17500 补齐 2904 期）。
  - 奖池金额要保留高精度：17500 只给整数，本地有 `.61` 这类小数时保留本地值。
  - `funcs/lottery_sources.py` 解析出的 `winnerDetails` 字符串格式必须与
    中彩网接口一致，`request_process_all_data.parse_awards()` 依赖它还原奖级列。
  - 只有 `data/*_lottery_data.csv` 与 `data/update_status.json` 会被自动提交。
    绝不要用 `git add -A`（会带入 `.DS_Store`、编辑器配置）。
  - `load_full_data()` 以 CSV mtime 作为缓存键；改动时保留该参数，
    否则每日更新后页面仍会显示旧数据。
  - 历史追加奖一旦被覆盖，用 `python funcs/restore_additional_bets.py <ref>`
    从旧提交恢复（默认 ref 为切换到 17500 之前的提交）。

## 本地与云端并行更新（推送冲突处理）

- **问题**: 本地脚本与 GitHub Actions 都会向同一批 CSV 追加最新期号，
  各自 commit 后分支分叉，直接 `git push` 必然被拒（non-fast-forward）；
  且两边都在文件顶部插入新行，普通 `git merge` 也会产生内容冲突。
- **方案**: `funcs/git_publish.py` 在 push 前先 `git fetch` 并与远端合并，
  冲突的数据文件用 `funcs/csv_union.py` **按期号取并集**解决
  （两边新增的期号都保留，共享期号保留本地版本）。
- **约束 when touching this pipeline**:
  - `funcs/csv_union.py` 按 **CSV 文本**处理单元格，不做数值解析——
    绝不能改用 pandas 读写数据文件，否则会把 `2` 写成 `2.0`，
    造成整文件重写、大幅增加冲突概率（历史上七乐彩/超级大乐透
    曾因此每次更新都产生 3000+ 行 diff）。
  - `data/update_status.json` 不是历史表而是「最近一次运行」的快照，
    合并时取 `last_run_at` 较新的一份，不要按期号并集。
  - 冲突文件列表必须用 `-c core.quotepath=false` 取，
    否则 git 返回带引号的八进制转义路径，中文文件名匹配不到。
  - 合并冲突时「本地侧」内容要从 `HEAD:<path>` 读，
    不能读工作区文件（工作区里是带冲突标记的内容）。

