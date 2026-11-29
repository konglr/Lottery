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

## Automated Data Update (自动数据更新)

- **Scheduler**: macOS launchd agent `com.clarkkong.lottery.datadaily`
  - **Config**: `scripts/com.clarkkong.lottery.datadaily.plist` (installed to `~/Library/LaunchAgents/`)
  - **Schedule**: Daily at 00:00 local time
  - **Runs**: `venv_315/bin/python request_data_update.py` from the project root
  - **Manual trigger**: `launchctl start com.clarkkong.lottery.datadaily`
  - **Logs**: `logs/data_update.out.log` / `logs/data_update.err.log`

- **Pipeline**: `request_data_update.py` → incremental fetch per lottery →
  `process_all_files()` → write `data/update_status.json` → commit + push to GitHub.
  The push is required: Streamlit Cloud redeploys from GitHub, so without it the
  cloud page keeps serving stale CSV data.

- **Status file**: `data/update_status.json` (writer: `funcs/update_status.py`)
  - Fields: `last_run_at`, `last_success_at`, `last_run_ok`, `last_error`, `lotteries`
  - Reader: `views/components.py:render_update_time_footer()` → sidebar footer
    (status dot + timestamp; tooltip lists each lottery's latest issue)

- **Constraints when touching this pipeline**:
  - `request_data_update.py` must `os.chdir(PROJECT_ROOT)` *before* importing
    `request_data_all` / `request_process_all_data` (they resolve paths via `os.getcwd()`).
  - Only `data/*_lottery_data.csv` and `data/update_status.json` are auto-committed.
    Never use `git add -A` (would sweep in `.DS_Store` and editor config).
  - `load_full_data()` is keyed on the CSV mtime; keep that parameter when
    changing it, or the page will serve stale data after a nightly update.
