"""本地运行的开奖数据更新脚本。

与 GitHub Actions 中运行的 `request_data_update_ci.py` 使用同一套数据源
（`data.17500.cn`）与合并逻辑，保证本地与云端结果一致。

区别仅在于最后一步：本地运行会直接把数据 commit + push 到 GitHub，
而 CI 中由 workflow 自行提交（通过 `--no-publish` 关闭本地推送）。

用法::

    python request_data_update.py              # 更新并推送
    python request_data_update.py --no-publish  # 只更新，不推送
"""

import os
import sys
import time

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

from funcs.lottery_sources import FIELD_SPECS, fetch_lottery
from funcs.merge_lottery_data import merge_lottery
from funcs.update_status import STATUS_FILE, build_status, read_status, write_status
from funcs.git_publish import publish_data_changes
from funcs.validate_data import validate_all, write_validation_status
from request_process_all_data import process_all_files


def main(publish=True, cross_check=False):
    """更新全部彩种数据。

    参数:
        publish: 是否在更新后执行 git commit + push（CI 中传 False）
        cross_check: 是否与中彩网接口交叉校验（该接口会拦截云主机 IP，
                     在 GitHub Actions 中不可用，本机运行可用）
    """
    data_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)

    previous = read_status(STATUS_FILE)
    last_success_at = previous.get("last_success_at")

    results = {}
    errors = []

    for name in FIELD_SPECS.keys():
        csv_path = os.path.join(data_dir, f"{name}_lottery_data.csv")
        try:
            df = fetch_lottery(name)
            updated, latest = merge_lottery(name, df, csv_path)
            results[name] = {
                "issue": latest,
                "updated": updated,
                "error": None,
            }
        except Exception as e:
            logging.exception(f"❌ {name} 更新失败: {e}")
            results[name] = {"issue": None, "updated": False, "error": str(e)}
            errors.append(f"{name}: {e}")
        time.sleep(1)

    # 重算派生列（奇偶、和值、跨度、连号统计等）
    try:
        process_all_files()
    except Exception as e:
        logging.exception(f"❌ 后期统计加工处理失败: {e}")
        errors.append(f"后期统计加工: {e}")

    # 校验数据：内部一致性 + （可选）与中彩网交叉校验
    # 校验不通过时不阻断更新，但会把状态标记为失败，页面显示红色告警。
    try:
        validation = validate_all(cross_check=cross_check)
        write_validation_status(validation, mark_failed=False)
        failed = [k for k, v in validation.items() if not v["ok"]]
        if failed:
            errors.append(f"数据校验未通过: {failed}")
    except Exception as e:
        logging.exception(f"❌ 数据校验执行失败: {e}")
        errors.append(f"数据校验: {e}")

    ok = not errors
    write_status(
        build_status(
            results=results,
            ok=ok,
            error="; ".join(errors) if errors else None,
            last_success_at=last_success_at,
        ),
        STATUS_FILE,
    )
    logging.info(f"📝 已写入更新状态: {STATUS_FILE}")

    # 提交并推送数据 + 状态文件，使 Streamlit Cloud 能自动重新部署
    if publish:
        publish_result = publish_data_changes(
            PROJECT_ROOT,
            commit_message="chore: 自动更新开奖数据",
        )
        logging.info(f"📤 Git 发布结果: {publish_result['message']}")
    else:
        logging.info("⏭️ 已跳过本地 git 推送（--no-publish），由外部流程提交")

    if ok:
        logging.info("🎉 全部彩种数据更新完成")
    else:
        logging.warning(f"⚠️ 更新完成，但存在以下问题: {'; '.join(errors)}")

    return 0 if ok else 1


if __name__ == "__main__":
    _no_publish = "--no-publish" in sys.argv[1:]
    _cross = "--cross-check" in sys.argv[1:]
    sys.exit(main(publish=not _no_publish, cross_check=_cross))
