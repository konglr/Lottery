import os
import sys
import time
import pandas as pd
import logging

# 项目根目录（脚本可能在任意工作目录下被定时任务调用）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 必须在导入 request_data_all 之前切换工作目录：
# 该模块在导入时用 os.getcwd() 定位日志文件，request_process_all_data 用相对路径 'data' 查找 CSV。
os.chdir(PROJECT_ROOT)

from request_data_all import requests_data, parse_lottery_data, get_latest_issue_from_system, process_ssq_data, normalize_issue
from request_process_all_data import process_all_files
from funcs.update_status import (
    STATUS_FILE,
    build_status,
    read_status,
    write_status,
)
from funcs.git_publish import publish_data_changes

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(PROJECT_ROOT, 'my_log_file.log'), encoding='utf-8')
    ]
)

# 彩种清单: key -> {"id": 接口彩种ID, "jc": 中文名}
LOTTERIES = {
    "ssq": {"id": "1", "jc": "双色球"},
    "d3": {"id": "2", "jc": "福彩3D"},
    "qlc": {"id": "3", "jc": "七乐彩"},
    "kl8": {"id": "6", "jc": "快乐8"},
    "dlt": {"id": "281", "jc": "超级大乐透"},
    "pl3": {"id": "283", "jc": "排列三"},
    "pl5": {"id": "284", "jc": "排列五"},
    "xqxc": {"id": "287", "jc": "七星彩"},
}


def get_local_latest_issue(filepath, lottery_id=None):
    """从本地 CSV 文件中获取最新的期号"""
    if not os.path.exists(filepath):
        return None
    try:
        df = pd.read_csv(filepath)
        if df.empty:
            return None
        # 假设期号是第一列且已排序或我们可以取最大值
        latest = df['issue'].max()
        if lottery_id:
            return normalize_issue(latest, lottery_id)
        return latest
    except Exception as e:
        logging.error(f"读取本地文件 {filepath} 出错: {e}")
        return None


def update_lottery_incremental(lottery_id, lottery_name, data_dir=None):
    """增量更新指定彩种的数据。

    返回字典: {"issue": 最新期号 or None, "updated": bool, "error": str or None}
    """
    data_dir = data_dir or os.path.join(PROJECT_ROOT, "data")
    filename = f"{lottery_name}_lottery_data.csv"
    filepath = os.path.join(data_dir, filename)

    local_latest = get_local_latest_issue(filepath, lottery_id)
    system_latest = get_latest_issue_from_system(lottery_id)

    if system_latest is None:
        logging.warning(f"⚠️ 无法获取 {lottery_name} 的系统最新期号，跳过。")
        return {"issue": local_latest, "updated": False, "error": "无法获取系统最新期号"}

    # 统一转换为整数进行比较
    try:
        system_latest_int = int(system_latest)
        local_latest_int = int(local_latest) if local_latest is not None else -1
    except ValueError:
        logging.error(f"期号转换格式错误: local={local_latest}, system={system_latest}")
        return {"issue": local_latest, "updated": False, "error": "期号格式错误"}

    if local_latest_int != -1 and local_latest_int >= system_latest_int:
        logging.info(f"✅ {lottery_name} 数据已是最新 (最新期号: {local_latest})。")
        return {"issue": local_latest, "updated": False, "error": None}

    logging.info(f"🔄 {lottery_name} 发现新数据: 本地 {local_latest} -> 系统 {system_latest}")

    if local_latest is None:
        # 如果没有本地数据，则退回到全量下载逻辑（或者报错提示用户先全量下载一次）
        logging.warning(f"⚠️ 未找到 {lottery_name} 本地数据，建议先运行 request_data_all.py 进行全量同步。")
        return {"issue": None, "updated": False, "error": "缺少本地数据，需先全量同步"}

    # 步骤：
    # 1. 请求最新的一页 (100条)
    # 2. 筛选出 issue > local_latest 的记录
    # 3. 将新记录合并到旧数据开头
    json_response = requests_data(1, 100, lottery_id)
    if not json_response:
        logging.error(f"❌ 抓取 {lottery_name} 增量数据失败")
        return {"issue": local_latest, "updated": False, "error": "抓取增量数据失败"}

    new_records = parse_lottery_data(json_response, lottery_id)
    if not new_records:
        logging.warning(f"⚠️ 解析 {lottery_name} 增量数据为空")
        return {"issue": local_latest, "updated": False, "error": "增量数据解析为空"}

    df_new = pd.DataFrame(new_records)
    # 过滤并且包含了本地最新期号，以便进行覆盖更新（处理中奖信息延迟到账的情况）
    df_new['issue'] = df_new['issue'].apply(lambda x: int(normalize_issue(x, lottery_id)))
    df_incremental = df_new[df_new['issue'] >= local_latest_int]

    if df_incremental.empty:
        logging.info(f"ℹ️ {lottery_name} 虽然最新期号不同，但未在最近 100 条中发现更高期号，可能已同步。")
        return {"issue": local_latest, "updated": False, "error": None}

    logging.info(f"➕ {lottery_name} 处理 {len(df_incremental)} 条记录 (含覆盖更新)")

    # 加载旧数据
    df_old = pd.read_csv(filepath)

    # 合并
    # 通过将新数据放在前面，然后 drop_duplicates 按照期号保留第一条，实现对旧记录的覆盖
    df_final = pd.concat([df_incremental, df_old], ignore_index=True)
    df_final['issue'] = df_final['issue'].astype(int)
    df_final = df_final.drop_duplicates(subset=['issue'], keep='first')

    # 按照期号降序排列以保证一致性
    df_final = df_final.sort_values('issue', ascending=False)

    # 保存覆盖
    df_final.to_csv(filepath, index=False, encoding='utf-8-sig')
    logging.info(f"💾 {lottery_name} 增量/覆盖更新完成，已保存至 {filepath}")

    return {"issue": int(df_final['issue'].max()), "updated": True, "error": None}


def main(publish=True):
    """更新全部彩种数据。

    参数:
        publish: 是否在更新后执行 git commit + push。
                 GitHub Actions 中传 False，由 workflow 自行提交推送。
    """
    data_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)

    previous = read_status(STATUS_FILE)
    last_success_at = previous.get("last_success_at")

    results = {}
    errors = []

    for key, value in LOTTERIES.items():
        name = value["jc"]
        try:
            outcome = update_lottery_incremental(value["id"], name, data_dir=data_dir)
        except Exception as e:
            logging.exception(f"❌ {name} 更新时发生未捕获异常: {e}")
            outcome = {"issue": None, "updated": False, "error": str(e)}

        results[name] = outcome
        if outcome.get("error"):
            errors.append(f"{name}: {outcome['error']}")

        # 每个彩种更新完后暂停一下，避免请求太频繁
        time.sleep(2)

    # 数据同步完成后，自动触发所有彩种数据的后期统计加工处理
    try:
        process_all_files()
    except Exception as e:
        logging.exception(f"❌ 后期统计加工处理失败: {e}")
        errors.append(f"后期统计加工: {e}")

    ok = not errors
    status = build_status(
        results=results,
        ok=ok,
        error="; ".join(errors) if errors else None,
        last_success_at=last_success_at,
    )
    write_status(status, STATUS_FILE)
    logging.info(f"📝 已写入更新状态: {STATUS_FILE}")

    # 提交并推送数据 + 状态文件，使 Streamlit Cloud 能自动重新部署。
    # 在 GitHub Actions 中由 workflow 自己执行 git push（权限/凭证由 Actions 提供），
    # 因此用 --no-publish 跳过这里的本地推送。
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
    # 支持 --no-publish：仅更新数据与状态文件，不执行 git commit/push
    _no_publish = "--no-publish" in sys.argv[1:]
    sys.exit(main(publish=not _no_publish))
