"""开奖数据 CSV 并集合并的回归测试。

本地脚本与 GitHub Actions 都会往同一批 CSV 追加最新期号，
两边各自 commit 后分支分叉，merge 会在「同一个位置各插入一行」处冲突。
`funcs/csv_union.py` 用「按期号取并集」解决这类冲突，
这些用例守住该行为：两边的期号都要保留，且共享期号不重复。
"""
import json
import os
import sys
import unittest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from funcs.csv_union import (
    merge_conflicting_files,
    merge_status_text,
    parse_csv,
    union_csv_text,
)


HEADER = "issue,openTime,红球1,蓝球\n"


class TestUnionCsv(unittest.TestCase):
    def test_keeps_issues_from_both_sides(self):
        ours = HEADER + "2026138,2026-12-01,1,5\n2026137,2026-11-28,2,6\n"
        theirs = HEADER + "2026137,2026-11-28,2,6\n2026136,2026-11-25,3,7\n"

        merged = union_csv_text(ours, theirs)
        header, rows = parse_csv(merged)

        issues = [r[0] for r in rows]
        self.assertEqual(issues, ["2026138", "2026137", "2026136"])
        # 共享期号只出现一次
        self.assertEqual(issues.count("2026137"), 1)

    def test_shared_issue_prefers_ours(self):
        ours = HEADER + "2026137,2026-11-28,2,6\n"
        theirs = HEADER + "2026137,2026-11-28,99,99\n"

        header, rows = parse_csv(union_csv_text(ours, theirs))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], "2")   # 保留 ours，而不是 theirs 的 99

    def test_sorted_by_issue_descending(self):
        ours = HEADER + "2026138,2026-12-01,1,5\n"
        theirs = HEADER + "2026139,2026-12-02,1,5\n2026137,2026-11-28,2,6\n"

        header, rows = parse_csv(union_csv_text(ours, theirs))
        self.assertEqual([r[0] for r in rows], ["2026139", "2026138", "2026137"])

    def test_numeric_issue_sort_not_lexicographic(self):
        """期号 2026100 与 202699 必须按数值排序，不能按字符串。"""
        ours = HEADER + "2026100,2026-07-01,1,5\n"
        theirs = HEADER + "202699,2026-03-01,1,5\n"

        header, rows = parse_csv(union_csv_text(ours, theirs))
        self.assertEqual([r[0] for r in rows], ["2026100", "202699"])

    def test_numeric_formatting_is_preserved(self):
        """合并不得把 `2` 改写成 `2.0` —— 这是整文件重写的根源。"""
        ours = HEADER + "2026137,2026-11-28,2,6\n"
        theirs = HEADER + "2026136,2026-11-25,3,7\n"

        merged = union_csv_text(ours, theirs)
        self.assertIn("2026137,2026-11-28,2,6", merged)
        self.assertNotIn("2.0", merged)
        self.assertNotIn("6.0", merged)

    def test_header_order_preserved(self):
        ours = HEADER + "2026137,2026-11-28,2,6\n"
        theirs = HEADER + "2026136,2026-11-25,3,7\n"

        merged = union_csv_text(ours, theirs)
        self.assertTrue(merged.startswith(HEADER))

    def test_columns_only_in_theirs_are_added(self):
        ours = "issue,openTime\n2026137,2026-11-28\n"
        theirs = "issue,openTime,蓝球\n2026136,2026-11-25,7\n"

        header, rows = parse_csv(union_csv_text(ours, theirs))
        self.assertEqual(header, ["issue", "openTime", "蓝球"])
        # 行按期号降序：rows[0] 是 ours 的 2026137，rows[1] 是 theirs 的 2026136
        self.assertEqual(rows[0][0], "2026137")
        # ours 侧没有的列留空
        self.assertEqual(rows[0][2], "")
        # theirs 侧该列有值
        self.assertEqual(rows[1][2], "7")

    def test_empty_side_is_handled(self):
        ours = HEADER + "2026137,2026-11-28,2,6\n"
        self.assertEqual(union_csv_text(ours, ""), ours)
        self.assertEqual(union_csv_text("", ours), ours)


class TestMergeStatus(unittest.TestCase):
    def test_newer_last_run_at_wins(self):
        ours = json.dumps({"last_run_at": "2026-12-02T17:19:45+08:00", "v": 2})
        theirs = json.dumps({"last_run_at": "2026-12-01T14:18:09+08:00", "v": 1})

        merged = json.loads(merge_status_text(ours, theirs))
        self.assertEqual(merged["v"], 2)

    def test_older_ours_loses(self):
        ours = json.dumps({"last_run_at": "2026-12-01T14:18:09+08:00", "v": 1})
        theirs = json.dumps({"last_run_at": "2026-12-02T17:19:45+08:00", "v": 2})

        merged = json.loads(merge_status_text(ours, theirs))
        self.assertEqual(merged["v"], 2)


class TestMergeConflictingFiles(unittest.TestCase):
    def test_dispatches_by_filename(self):
        ours = HEADER + "2026137,2026-11-28,2,6\n"
        theirs = HEADER + "2026136,2026-11-25,3,7\n"

        merged = merge_conflicting_files(ours, theirs, "快乐8_lottery_data.csv")
        self.assertIsNotNone(merged)
        self.assertIn("2026136", merged)

        status_ours = json.dumps({"last_run_at": "2026-12-02T00:00:00+08:00"})
        status_theirs = json.dumps({"last_run_at": "2026-12-01T00:00:00+08:00"})
        merged_status = merge_conflicting_files(status_ours, status_theirs, "update_status.json")
        self.assertEqual(json.loads(merged_status)["last_run_at"], "2026-12-02T00:00:00+08:00")

    def test_unknown_file_is_not_handled(self):
        self.assertIsNone(merge_conflicting_files("a", "b", "README.md"))


if __name__ == "__main__":
    unittest.main()
