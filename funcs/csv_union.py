"""开奖数据 CSV 的「按期号取并集」合并。

背景
----
本地脚本与 GitHub Actions 都会向同一批 `data/*_lottery_data.csv` 追加最新期号。
两边各自 commit 后，Git 会在「同一个位置各插入一行」处产生内容冲突
（`data/快乐8_lottery_data.csv` 等文件均如此）。

但开奖数据本身是**只追加、按期号唯一**的历史表，正确做法不是二选一，
而是把两边的行合并起来：

  - 只在一侧出现的期号 → 全部保留；
  - 两边都有的期号     → 保留本地（ours）那一份。

本模块只依赖标准库，并且**按 CSV 文本处理单元格**，不做任何数值解析，
因此不会把 `2` 写成 `2.0`，也不会改变既有文件的列序、分隔符与换行风格。

`data/update_status.json` 不是历史表而是「最近一次运行」的快照，
它的合并规则不同：取 `last_run_at` 较新的一份。
"""

import csv
import io
import json

# 状态文件名（与 data/update_status.json 对应）
STATUS_BASENAME = "update_status.json"


def parse_csv(text):
    """解析 CSV 文本，返回 (表头, 数据行列表)。"""
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def dump_csv(header, rows):
    """把表头与数据行写成 CSV 文本（LF 换行，与既有数据文件一致）。"""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def issue_sort_key(value):
    """期号排序键：数字期号按数值降序，非数字排在后面。"""
    text = str(value).strip()
    try:
        return (0, -int(text))
    except (TypeError, ValueError):
        return (1, text)


def union_rows(ours_header, ours_rows, theirs_header, theirs_rows, key="issue"):
    """按 key 取并集合并两组数据行。

    只在一侧出现的行全部保留；两侧都有的行保留 ours。
    返回 (合并后的表头, 合并后的数据行)。
    """
    header = list(ours_header)
    for col in theirs_header:
        if col not in header:
            header.append(col)

    if key not in ours_header:
        # 没有主键列时无法按期号合并，退回「只用 ours」
        return header, [list(r) for r in ours_rows]

    ours_key_idx = ours_header.index(key)
    theirs_key_idx = theirs_header.index(key) if key in theirs_header else None

    # 把 theirs 的行按列名映射到合并后的表头空间
    remapped = []
    for row in theirs_rows:
        new_row = [""] * len(header)
        for i, col in enumerate(theirs_header):
            if col in header and i < len(row):
                new_row[header.index(col)] = row[i]
        remapped.append(new_row)

    def key_of(row, idx):
        if idx is None or idx >= len(row):
            return ""
        return row[idx].strip()

    merged = []
    seen = set()
    for row in ours_rows:
        seen.add(key_of(row, ours_key_idx))
        new_row = list(row) + [""] * (len(header) - len(row))
        merged.append(new_row)
    for row in remapped:
        k = key_of(row, theirs_key_idx)
        if k in seen:
            continue
        seen.add(k)
        merged.append(row)

    merged.sort(key=lambda r: issue_sort_key(key_of(r, ours_key_idx)))
    return header, merged


def union_csv_text(ours_text, theirs_text, key="issue"):
    """两份 CSV 文本按期号取并集，返回合并后的 CSV 文本。"""
    ours_header, ours_rows = parse_csv(ours_text)
    theirs_header, theirs_rows = parse_csv(theirs_text)

    if not ours_header:
        return theirs_text
    if not theirs_header:
        return ours_text

    header, merged = union_rows(ours_header, ours_rows, theirs_header, theirs_rows, key)
    return dump_csv(header, merged)


def merge_status_text(ours_text, theirs_text):
    """合并状态文件：取 `last_run_at` 较新的一份。"""
    def stamp(text):
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            return ""
        if not isinstance(data, dict):
            return ""
        return str(data.get("last_run_at") or "")

    return ours_text if stamp(ours_text) >= stamp(theirs_text) else theirs_text


def merge_conflicting_files(ours_text, theirs_text, basename):
    """按文件名类型选择合并策略，返回合并后的文本。

    - `*_lottery_data.csv` → 按期号取并集
    - `update_status.json` → 取更新时间较新的一份
    - 其他 → 返回 None（不自动处理）
    """
    if basename == STATUS_BASENAME:
        return merge_status_text(ours_text, theirs_text)
    if basename.endswith("_lottery_data.csv"):
        return union_csv_text(ours_text, theirs_text)
    return None
