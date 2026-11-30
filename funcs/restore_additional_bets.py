"""从 git 历史恢复「追加投注」奖级数据。

背景：17500 数据源不提供「追加投注」(addToBetWinner) 的奖级信息，
而本项目的 CSV 依赖中彩网接口的该字段来还原：
  - 双色球的 二等奖/六等奖 追加注数与追加奖金
  - 超级大乐透 各奖级的 追加注数与追加奖金（几乎每期都有）

合并逻辑已改为「移植旧数据的追加奖」，但历史上已被覆盖掉的行需要从
git 中恢复。本脚本从指定的历史提交读回原始 CSV，把其中的追加奖
移植回当前 CSV，然后重跑 `process_all_files()` 重新生成派生列。

用法::

    python funcs/restore_additional_bets.py [历史提交号]
"""

import ast
import io
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

sys.path.insert(0, PROJECT_ROOT)

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()],
)

import pandas as pd

from request_process_all_data import process_all_files

# 需要恢复追加奖的彩种
TARGETS = ["双色球", "超级大乐透"]

# 默认使用的历史提交（切换到 17500 数据源之前的最后一次提交）
DEFAULT_REF = "9e9ee41c"


def _git_show(ref, path):
    """从 git 读回某个文件的内容。"""
    proc = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=PROJECT_ROOT, capture_output=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _addon_map(details):
    """从 winnerDetails 提取 {awardEtc: 追加奖dict}，只保留有值的。

    键用 `awardEtc` 而非 `remark`：大乐透的一等奖与二等奖 remark 都是「基本」，
    只有 awardEtc（'1' / '2' / ...）能唯一标识奖级。
    """
    if not details or (isinstance(details, float) and pd.isna(details)):
        return {}
    try:
        items = ast.literal_eval(details) if isinstance(details, str) else details
    except (ValueError, SyntaxError):
        return {}
    if not isinstance(items, list):
        return {}

    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        addon = item.get('addToBetWinner')
        if not isinstance(addon, dict):
            continue
        num = addon.get('awardNum')
        if num in (None, '', 0, '0'):
            continue
        key = str(item.get('awardEtc', ''))
        out[key] = addon
    return out


def restore(lottery_name, ref=DEFAULT_REF):
    """把历史提交中的追加奖移植回当前 CSV。返回恢复的期数。"""
    path = f"data/{lottery_name}_lottery_data.csv"
    raw = _git_show(ref, path)
    if raw is None:
        logging.warning(f"⚠️ 无法从 {ref} 读取 {path}")
        return 0

    old = pd.read_csv(io.BytesIO(raw))
    if 'winnerDetails' not in old.columns:
        return 0

    csv_path = os.path.join(PROJECT_ROOT, path)
    current = pd.read_csv(csv_path)

    # 以期号为键，建立 {期号: {奖级: 追加奖}}
    old_addons = {}
    for _, r in old.iterrows():
        amap = _addon_map(r.get('winnerDetails'))
        if amap:
            old_addons[int(r['issue'])] = amap

    if not old_addons:
        logging.info(f"{lottery_name}: 历史提交中没有追加奖数据")
        return 0

    restored = 0
    for idx, r in current.iterrows():
        issue = int(r['issue'])
        if issue not in old_addons:
            continue
        amap = old_addons[issue]
        current_details = r.get('winnerDetails')
        try:
            items = ast.literal_eval(current_details) if isinstance(current_details, str) else current_details
        except (ValueError, SyntaxError):
            continue
        if not isinstance(items, list):
            continue

        changed = False
        for item in items:
            if not isinstance(item, dict):
                continue
            key = str(item.get('awardEtc', ''))
            addon = amap.get(key)
            if addon is None:
                continue
            current_addon = item.get('addToBetWinner')
            need = addon.get('awardNum') not in (None, '', 0, '0')
            have = (isinstance(current_addon, dict)
                    and current_addon.get('awardNum') not in (None, '', 0, '0'))
            if need and not have:
                item['addToBetWinner'] = addon
                changed = True
        if changed:
            current.at[idx, 'winnerDetails'] = str(items)
            restored += 1

    if restored:
        current.to_csv(csv_path, index=False, encoding='utf-8-sig')
        logging.info(f"💾 {lottery_name}: 恢复了 {restored} 期的追加奖数据")
    else:
        logging.info(f"{lottery_name}: 无需恢复")
    return restored


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REF
    logging.info(f"从提交 {ref} 恢复追加奖数据")
    total = 0
    for name in TARGETS:
        total += restore(name, ref)
    logging.info(f"共恢复 {total} 期")

    # 重新生成派生列（追加奖参与奖级列的重建）
    logging.info("重新计算派生列...")
    process_all_files()
    logging.info("✅ 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
