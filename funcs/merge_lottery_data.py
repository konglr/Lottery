"""把 17500 抓取到的数据合并进现有的 CSV。

项目 CSV 中除了号码/销售额/奖级这些 17500 能提供的字段外，
还包含 `winnerDetails` 解析出的派生列（奇偶、和值、跨度、连号统计等），
以及中彩网接口特有的原始列。

因此更新时不能整表覆盖，而是：
  1. 只取 17500 中比本地更新的期号（含本地最新一期，用于覆盖中奖信息延迟到账的情况）；
  2. 把这些新行的核心字段（号码、日期、销售额、奖池、奖级）写入本地 CSV；
  3. 再由 `request_process_all_data.process_all_files()` 重新计算派生列。
"""

import logging
import os

import pandas as pd

from funcs.lottery_sources import FIELD_SPECS


def _issue_int(value):
    """期号转为 int（17500 中期号可能是 '04101' 这类带前导零的形式）。"""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def merge_lottery(lottery_name, new_df, csv_path, keep_rows=None):
    """把新抓取的数据合并进本地 CSV，返回 (是否更新, 最新期号)。

    参数:
        lottery_name: 彩种名
        new_df: 17500 解析出的 DataFrame
        csv_path: 本地 CSV 路径
        keep_rows: 只保留最近多少期；默认 None（保留全部历史）
    """
    if not os.path.exists(csv_path):
        logging.warning(f"⚠️ 本地不存在 {csv_path}，跳过合并")
        return False, None

    old = pd.read_csv(csv_path)
    if old.empty:
        logging.warning(f"⚠️ {csv_path} 为空，跳过合并")
        return False, None

    old_issues = {_issue_int(v) for v in old['issue']}
    local_max = max(i for i in old_issues if i is not None)

    new = new_df.copy()
    new['_issue_int'] = new['issue'].map(_issue_int)
    # 只保留「本地最新期号及以后」的行：既能覆盖最新一期的中奖信息，
    # 又不会把历史数据整体替换掉（历史派生列来自中彩网原始数据，更完整）。
    to_apply = new[new['_issue_int'] >= local_max]

    if to_apply.empty:
        logging.info(f"ℹ️ {lottery_name} 无新期号（本地最新 {local_max}）")
        return False, local_max

    latest = int(to_apply['_issue_int'].max())
    if latest == local_max and len(to_apply) == 1:
        # 可能只是中奖信息延迟到账，仍需覆盖
        logging.info(f"🔄 {lottery_name} 覆盖更新最新期 {latest}")

    merged = old.merge(to_apply.drop(columns=['_issue_int']), on='issue',
                        how='left', suffixes=('', '_new'))

    # 覆盖新数据提供的列（仅限 17500 能提供的字段）
    overwrite_cols = [
        'openTime', 'saleMoney', 'prizePoolMoney', 'winnerDetails',
    ] + [f'红球{i}' for i in range(1, FIELD_SPECS[lottery_name].red_count + 1)]
    spec = FIELD_SPECS[lottery_name]
    if spec.blue_count == 1:
        overwrite_cols.append('蓝球')
    elif spec.blue_count == 2:
        overwrite_cols += ['蓝球1', '蓝球2']
    for tier in spec.prize_tiers:
        overwrite_cols += [f'{tier}注数', f'{tier}奖金']

    for col in overwrite_cols:
        if col in merged.columns and f'{col}_new' in merged.columns:
            new_vals = merged[f'{col}_new']
            # 仅在有新值时覆盖，避免把历史的有效值覆盖成 NaN
            mask = new_vals.notna()
            merged.loc[mask, col] = new_vals[mask]
    merged = merged.drop(columns=[c for c in merged.columns if c.endswith('_new')])

    merged = merged.sort_values('issue', ascending=False).reset_index(drop=True)
    if keep_rows:
        merged = merged.head(keep_rows)

    merged.to_csv(csv_path, index=False, encoding='utf-8-sig')
    logging.info(f"💾 {lottery_name} 已更新至期号 {latest}，共 {len(merged)} 期")
    return True, latest
