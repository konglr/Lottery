"""把 17500 抓取到的数据合并进现有的 CSV。

项目 CSV 中除了号码/销售额/奖级这些 17500 能提供的字段外，
还包含 `winnerDetails` 解析出的派生列（奇偶、和值、跨度、连号统计等），
以及中彩网接口特有的原始列。

因此更新时不能整表覆盖，而是：
  1. 只取 17500 中比本地更新的期号（含本地最新一期，用于覆盖中奖信息延迟到账的情况）；
  2. 把这些新行的核心字段（号码、日期、销售额、奖池、奖级）写入本地 CSV；
  3. 再由 `request_process_all_data.process_all_files()` 重新计算派生列。
"""

import ast
import logging
import os

import pandas as pd

from funcs.lottery_sources import FIELD_SPECS


def _merge_additional_bets(old_details, new_details):
    """把原渠道（zhcw）提供的「追加奖」信息合并进新数据源的 winnerDetails。

    17500 只提供基本投注的奖级，没有「追加投注」数据。
    若直接用 17500 的 winnerDetails 覆盖，会把双色球/大乐透的追加奖清空，
    导致页面上「追加注数/追加奖金」变成 NaN。

    这里按奖级名称把旧数据里的追加奖（addToBetWinner）移植到新数据中。
    """
    if not old_details or not new_details:
        return new_details

    try:
        old_items = ast.literal_eval(old_details) if isinstance(old_details, str) else old_details
        new_items = ast.literal_eval(new_details) if isinstance(new_details, str) else new_details
    except (ValueError, SyntaxError):
        return new_details

    if not isinstance(old_items, list) or not isinstance(new_items, list):
        return new_details

    # 旧数据中按 awardEtc 索引「有值的追加奖」
    # 注意：大乐透的一等奖/二等奖 remark 都是「基本」，
    # 只有 awardEtc 能唯一标识奖级，因此用它做键。
    old_addons = {}
    for item in old_items:
        if not isinstance(item, dict):
            continue
        addon = item.get('addToBetWinner')
        if not isinstance(addon, dict):
            continue
        num = addon.get('awardNum')
        if num in (None, '', 0, '0'):
            continue
        old_addons[str(item.get('awardEtc', ''))] = addon

    if not old_addons:
        return new_details

    for item in new_items:
        if not isinstance(item, dict):
            continue
        addon = old_addons.get(str(item.get('awardEtc', '')))
        if addon is not None:
            item['addToBetWinner'] = addon

    return str(new_items)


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

    # 分两部分处理：
    # a) 「本地最新期号及以后」的行 —— 覆盖更新（最新一期的中奖信息可能延迟到账）
    to_apply = new[new['_issue_int'] >= local_max]
    # b) 历史行中本地为空的字段 —— 用 17500 回填
    #    例：七乐彩的「红球7」，中彩网接口对早期期次未给出，但 17500 有完整数据。
    #    这里只回填「本地为空、新数据有值」的单元格，不覆盖已有值。
    to_backfill = new[new['_issue_int'] < local_max]

    if to_apply.empty and to_backfill.empty:
        logging.info(f"ℹ️ {lottery_name} 无新期号（本地最新 {local_max}）")
        return False, local_max

    latest = int(to_apply['_issue_int'].max()) if not to_apply.empty else local_max
    if not to_apply.empty and latest == local_max and len(to_apply) == 1:
        # 可能只是中奖信息延迟到账，仍需覆盖
        logging.info(f"🔄 {lottery_name} 覆盖更新最新期 {latest}")

    # 合并待写入的行：覆盖用的最新期 + 用于回填的历史期
    # 用 outer 连接：新期号（本地还没有的）也要保留下来，
    # 否则 how='left' 会把新期号直接丢掉。
    to_write = pd.concat([to_apply, to_backfill], ignore_index=True)
    merged = old.merge(to_write, on='issue', how='outer', suffixes=('', '_new'))
    # outer 会引入 NaN 行（只有新数据有的期号），这些行没有历史派生列，
    # 由后面的 process_all_files() 统一重算。
    is_new_row = merged['openTime_new'].notna() & merged['openTime'].isna()
    if is_new_row.any():
        new_issues = sorted(merged.loc[is_new_row, 'issue'].tolist())
        shown = new_issues if len(new_issues) <= 5 else (
            [new_issues[0], '...', new_issues[-1]])
        logging.info(f"➕ {lottery_name} 新增 {len(new_issues)} 期: {shown}")

    # 覆盖新数据提供的列（仅限 17500 能提供的字段）
    # 注意：winnerDetails 不在此列表中——它需要单独处理，
    # 以便把原渠道的「追加奖」移植进来（见下方 _merge_additional_bets）。
    overwrite_cols = [
        'openTime', 'saleMoney', 'prizePoolMoney',
    ] + [f'红球{i}' for i in range(1, FIELD_SPECS[lottery_name].red_count + 1)]
    spec = FIELD_SPECS[lottery_name]
    if spec.blue_count == 1:
        overwrite_cols.append('蓝球')
    elif spec.blue_count == 2:
        overwrite_cols += ['蓝球1', '蓝球2']
    for tier in spec.prize_tiers:
        overwrite_cols += [f'{tier}注数', f'{tier}奖金']

    # 区分两类行：
    #   - 最新期及以后：直接用新数据覆盖
    #   - 历史期：只在「本地为空」时回填，不覆盖已有值
    is_latest = merged['_issue_int'] >= local_max if '_issue_int' in merged.columns else None

    for col in overwrite_cols:
        if col not in merged.columns or f'{col}_new' not in merged.columns:
            continue
        new_vals = merged[f'{col}_new']
        has_new = new_vals.notna()
        if is_latest is None:
            merged.loc[has_new, col] = new_vals[has_new]
        else:
            # 历史行：本地为空才回填
            local_empty = merged[col].isna()
            backfill = has_new & local_empty & (~is_latest)
            merged.loc[backfill, col] = new_vals[backfill]
            # 最新期：直接覆盖
            overwrite = has_new & is_latest
            merged.loc[overwrite, col] = new_vals[overwrite]
            if backfill.any():
                logging.info(f"   ↩️ 回填 {col}: {int(backfill.sum())} 个历史空值")

    # 奖池金额：17500 只保留整数，会丢失原渠道的小数部分（如 811886692.61）。
    # 这里在本地已有更精确的值时保留本地值，只在本地为空时才用新值。
    for col in ('prizePoolMoney', 'saleMoney'):
        if col not in merged.columns or f'{col}_new' not in merged.columns:
            continue
        local_vals = pd.to_numeric(merged[col], errors='coerce')
        new_nums = pd.to_numeric(merged[f'{col}_new'], errors='coerce')
        # 本地值比新值更精细（有小数部分且不完全相等）时，保留本地值
        more_precise = (
            local_vals.notna() & new_nums.notna()
            & (local_vals != new_nums)
            & (local_vals % 1 != 0)
        )
        merged.loc[more_precise, col] = local_vals[more_precise]
        if more_precise.any():
            logging.info(f"   🔒 保留 {col} 的高精度值: {int(more_precise.sum())} 行")

    # winnerDetails 单独处理：保留原渠道提供的「追加奖」信息
    if 'winnerDetails' in merged.columns and 'winnerDetails_new' in merged.columns:
        mask = merged['winnerDetails_new'].notna()
        for idx in merged.index[mask]:
            merged.at[idx, 'winnerDetails'] = _merge_additional_bets(
                merged.at[idx, 'winnerDetails'],
                merged.at[idx, 'winnerDetails_new'],
            )

    merged = merged.drop(columns=[c for c in merged.columns if c.endswith('_new')])
    if '_issue_int' in merged.columns:
        merged = merged.drop(columns=['_issue_int'])

    merged = merged.sort_values('issue', ascending=False).reset_index(drop=True)
    if keep_rows:
        merged = merged.head(keep_rows)

    merged.to_csv(csv_path, index=False, encoding='utf-8-sig')
    logging.info(f"💾 {lottery_name} 已更新至期号 {latest}，共 {len(merged)} 期")
    return True, latest
