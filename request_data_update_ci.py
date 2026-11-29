"""GitHub Actions 中使用的开奖数据更新脚本。

与本地的 `request_data_update.py` 共用同一套抓取与合并逻辑，
区别仅在于不执行 git commit/push（由 workflow 自行完成，
因为 Actions 的凭证与权限由 GITHUB_TOKEN 提供）。

流程：
  1. 从 `data.17500.cn` 抓取全部 8 个彩种的历史数据
     （中彩网 / 福彩官网 / 体彩官网对 CI runner 的 IP 均被 WAF 拦截）；
  2. 把新数据合并进 `data/*_lottery_data.csv`；
  3. 运行 `process_all_files()` 重算派生列（奇偶/和值/跨度/连号等）；
  4. 写入 `data/update_status.json`，供页面侧边栏展示最后更新时间。
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(PROJECT_ROOT, 'my_log_file.log'), encoding='utf-8')
    ],
)

import request_data_update

if __name__ == "__main__":
    # publish=False：由 workflow 负责 git add / commit / push
    sys.exit(request_data_update.main(publish=False))
