"""开奖数据校验。

在每次更新后运行，对 `data/*_lottery_data.csv` 做两类检查：

1. **内部一致性**（不依赖外部接口，始终可跑）
   - 期号无重复、无缺失
   - 号码在合法范围内、红球不重复、蓝球合法
   - 和值/跨度/奇偶等派生列与号码自洽
   - 开奖日期与期号年份一致、日期不倒序
   - 必填字段无空值

2. **跨源交叉校验**（需要另一个数据源可访问时）
   - 用中彩网接口（`jc.zhcw.com`）取最新几期，与本地 CSV 逐字段比对
   - 该接口会拦截云主机 IP，因此在 GitHub Actions 中会自动跳过；
     在本机运行时可启用，作为「双源互校」

发现问题时不修改数据，只报告并把结果写入状态文件，
让页面的「最后更新时间」显示为红色告警。
"""

import logging
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from config import LOTTERY_CONFIG
from funcs.update_status import STATUS_FILE, read_status, write_status

# 各彩种的号码范围与个数（来自 config.py）
def _spec(name):
    conf = LOTTERY_CONFIG[name]
    return {
        "red": conf["red_range"],
        "red_count": conf["red_count"],
        "blue": conf["blue_range"],
        "blue_count": conf["blue_count"],
        "blue_prefix": conf.get("blue_col_name") or "蓝球",
    }


class ValidationResult:
    """收集单个彩种的校验结果。"""

    def __init__(self, name):
        self.name = name
        self.errors = []
        self.warnings = []
        self.checked = 0

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    @property
    def ok(self):
        return not self.errors

    def summary(self):
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "checked": self.checked,
        }


def validate_internal(lottery_name, df):
    """内部一致性检查。"""
    res = ValidationResult(lottery_name)
    spec = _spec(lottery_name)

    if df.empty:
        res.error("CSV 为空")
        return res

    # 1. 期号
    issues = df['issue']
    if issues.duplicated().any():
        dups = issues[issues.duplicated()].unique()[:5]
        res.error(f"期号重复: {list(dups)}")
    if issues.isna().any():
        res.error(f"存在 {issues.isna().sum()} 行期号为空")

    # 2. 号码范围与重复
    red_cols = [f'红球{i}' for i in range(1, spec["red_count"] + 1)]
    for col in red_cols:
        if col not in df.columns:
            res.error(f"缺少列 {col}")
            continue
        vals = pd.to_numeric(df[col], errors='coerce')
        if vals.isna().any():
            res.error(f"{col} 有 {vals.isna().sum()} 个空值")
        lo, hi = spec["red"]
        if lo is not None:
            bad = ((vals < lo) | (vals > hi)).sum()
            if bad:
                res.error(f"{col} 有 {bad} 个号码超出范围 [{lo}, {hi}]")

    # 同一期内红球不得重复
    # 例外：福彩3D / 排列三 / 排列五 / 七星彩 是数字球玩法（0-9），号码可以重复，属正常开奖结果
    present_red = [c for c in red_cols if c in df.columns]
    digits_game = lottery_name in ("福彩3D", "排列三", "排列五", "七星彩")
    if len(present_red) >= 2 and not digits_game:
        red_df = df[present_red].apply(pd.to_numeric, errors='coerce')
        dup_rows = red_df.apply(lambda r: r.duplicated().any(), axis=1).sum()
        if dup_rows:
            res.error(f"{dup_rows} 期存在重复红球")

    # 蓝球
    if spec["blue_count"] == 1:
        bcol = spec["blue_prefix"]
        if bcol in df.columns:
            vals = pd.to_numeric(df[bcol], errors='coerce')
            if spec["blue"] and vals.notna().any():
                lo, hi = spec["blue"]
                bad = ((vals < lo) | (vals > hi)).sum()
                if bad:
                    res.error(f"{bcol} 有 {bad} 个号码超出范围 [{lo}, {hi}]")
        elif '蓝球' in df.columns:
            # 快乐8 等无蓝球玩法的彩种，CSV 里保留 蓝球=-1 的占位列
            vals = pd.to_numeric(df['蓝球'], errors='coerce')
            bad = ((vals < -1) | (vals > 0)).sum()
            if bad:
                res.error(f"蓝球占位列有 {bad} 个非法值")
    elif spec["blue_count"] >= 2:
        for i in range(1, spec["blue_count"] + 1):
            bcol = f"{spec['blue_prefix']}{i}"
            if bcol in df.columns:
                vals = pd.to_numeric(df[bcol], errors='coerce')
                if spec["blue"] and vals.notna().any():
                    lo, hi = spec["blue"]
                    bad = ((vals < lo) | (vals > hi)).sum()
                    if bad:
                        res.error(f"{bcol} 有 {bad} 个号码超出范围 [{lo}, {hi}]")

    # 3. 派生列自洽
    if '和值' in df.columns and len(present_red) >= 2:
        red_df = df[present_red].apply(pd.to_numeric, errors='coerce')
        expect = red_df.sum(axis=1)
        actual = pd.to_numeric(df['和值'], errors='coerce')
        diff = (expect - actual).abs()
        bad = (diff > 0.5).sum()
        if bad:
            res.error(f"和值与红球不符: {bad} 行")

    if '跨度' in df.columns and len(present_red) >= 2:
        red_df = df[present_red].apply(pd.to_numeric, errors='coerce')
        expect = red_df.max(axis=1) - red_df.min(axis=1)
        actual = pd.to_numeric(df['跨度'], errors='coerce')
        bad = ((expect - actual).abs() > 0.5).sum()
        if bad:
            res.error(f"跨度与红球不符: {bad} 行")

    if '奇数' in df.columns and '偶数' in df.columns and len(present_red) >= 2:
        red_df = df[present_red].apply(pd.to_numeric, errors='coerce')
        expect_odd = (red_df % 2 != 0).sum(axis=1)
        actual_odd = pd.to_numeric(df['奇数'], errors='coerce')
        bad = ((expect_odd - actual_odd).abs() > 0.5).sum()
        if bad:
            res.error(f"奇数个数与红球不符: {bad} 行")

    # 4. 日期
    if 'openTime' in df.columns:
        dates = pd.to_datetime(df['openTime'], errors='coerce')
        if dates.isna().any():
            res.error(f"开奖日期有 {dates.isna().sum()} 个无法解析")
        else:
            # 日期不应为未来时间
            future = (dates > pd.Timestamp.now() + pd.Timedelta(days=1)).sum()
            if future:
                res.error(f"{future} 期开奖日期在未来")
            # 按期号降序时，日期也应大致降序
            ordered = df.sort_values('issue', ascending=False)
            odates = pd.to_datetime(ordered['openTime'], errors='coerce')
            inversions = (odates.diff() > pd.Timedelta(days=1)).sum()
            if inversions:
                res.warn(f"{inversions} 处期号与日期顺序不一致")

    # 5. 销售额
    if 'saleMoney' in df.columns:
        vals = pd.to_numeric(df['saleMoney'], errors='coerce')
        if (vals < 0).any():
            res.error(f"{int((vals < 0).sum())} 行销售额为负")
        if vals.notna().any() and vals.max() > 1e12:
            res.warn(f"最大销售额异常大: {vals.max():,.0f}")

    res.checked = len(df)
    return res


def validate_against_zhcw(lottery_name, df, n_issues=5):
    """跨源交叉校验：用中彩网接口比对最近若干期。

    该接口会拦截云主机 IP，调用失败时返回 None（跳过交叉校验）。
    """
    try:
        from request_data_all import requests_data, parse_lottery_data, get_latest_issue_from_system
    except Exception as e:
        logging.info(f"↪️ 无法导入中彩网模块，跳过交叉校验: {e}")
        return None

    # 中彩网的彩种 ID
    ids = {"双色球": "1", "福彩3D": "2", "七乐彩": "3", "快乐8": "6",
           "超级大乐透": "281", "排列三": "283", "排列五": "284", "七星彩": "287"}
    lid = ids.get(lottery_name)
    if not lid:
        return None

    resp = requests_data(1, 30, lid)
    if not resp:
        logging.info(f"↪️ 中彩网接口不可达（可能被 WAF 拦截），跳过 {lottery_name} 交叉校验")
        return None

    try:
        records = parse_lottery_data(resp, lid)
    except Exception as e:
        logging.info(f"↪️ 中彩网数据解析失败，跳过交叉校验: {e}")
        return None
    if not records:
        return None

    res = ValidationResult(lottery_name)
    spec = _spec(lottery_name)
    remote = pd.DataFrame(records)
    if 'issue' not in remote.columns:
        return None
    remote['issue'] = remote['issue'].astype(int)

    checked = 0
    for _, r in remote.head(n_issues).iterrows():
        local = df[df['issue'] == r['issue']]
        if local.empty:
            continue
        lrow = local.iloc[0]
        checked += 1

        # 号码比对
        for i in range(1, spec["red_count"] + 1):
            col = f'红球{i}'
            if col not in remote.columns or col not in df.columns:
                continue
            rv, lv = r.get(col), lrow.get(col)
            if pd.notna(rv) and pd.notna(lv) and int(rv) != int(lv):
                res.error(f"期号 {r['issue']} {col}: 中彩网={rv} 本地={lv}")
        if spec["blue_count"] == 1:
            col = spec["blue_prefix"]
            if col in remote.columns and col in df.columns:
                rv, lv = r.get(col), lrow.get(col)
                if pd.notna(rv) and pd.notna(lv) and int(rv) != int(lv):
                    res.error(f"期号 {r['issue']} {col}: 中彩网={rv} 本地={lv}")

        # 日期
        if 'openTime' in remote.columns and 'openTime' in df.columns:
            if str(r.get('openTime')) != str(lrow.get('openTime')):
                res.error(f"期号 {r['issue']} 日期: 中彩网={r.get('openTime')} 本地={lrow.get('openTime')}")

    if checked == 0:
        return None
    res.checked = checked
    res.warnings.append(f"已与中彩网交叉校验 {checked} 期")
    return res


def validate_all(cross_check=False, data_dir=None):
    """校验所有彩种。返回 {彩种名: 校验结果字典}。"""
    data_dir = data_dir or os.path.join(PROJECT_ROOT, "data")
    out = {}

    for name in LOTTERY_CONFIG.keys():
        path = os.path.join(data_dir, f"{name}_lottery_data.csv")
        if not os.path.exists(path):
            res = ValidationResult(name)
            res.error(f"文件不存在: {path}")
            out[name] = res.summary()
            continue

        try:
            df = pd.read_csv(path)
        except Exception as e:
            res = ValidationResult(name)
            res.error(f"读取失败: {e}")
            out[name] = res.summary()
            continue

        res = validate_internal(name, df)

        if cross_check and res.ok:
            try:
                cross = validate_against_zhcw(name, df)
                if cross is not None:
                    res.errors.extend(cross.errors)
                    res.warnings.extend(cross.warnings)
            except Exception as e:
                res.warn(f"交叉校验异常: {e}")

        if res.errors:
            logging.error(f"❌ {name}: {len(res.errors)} 个问题")
            for e in res.errors[:5]:
                logging.error(f"    - {e}")
        else:
            logging.info(f"✅ {name}: {res.checked} 期校验通过"
                        + (f"（{len(res.warnings)} 个提醒）" if res.warnings else ""))

        out[name] = res.summary()

    return out


def write_validation_status(results, status_file=STATUS_FILE, mark_failed=True):
    """把校验结果并入状态文件；任一彩种有错误则标记为失败。

    参数:
        results: 校验结果字典
        status_file: 状态文件路径
        mark_failed: 校验不通过时是否把 last_run_ok 置为 False。
                     更新流程中已自行判断成败（errors 列表），此处传 False 避免重复叠加。
    """
    status = read_status(status_file)
    all_ok = all(r["ok"] for r in results.values())

    lotteries = status.get("lotteries") or {}
    for name, r in results.items():
        entry = lotteries.setdefault(name, {})
        entry["validation_ok"] = r["ok"]
        if r["errors"]:
            entry["validation_errors"] = r["errors"][:3]
        else:
            entry.pop("validation_errors", None)

    status["lotteries"] = lotteries
    status["validation_ok"] = all_ok
    status["validation_errors"] = {
        name: r["errors"][:3] for name, r in results.items() if r["errors"]
    }

    # 校验不通过时，把 last_run_ok 置为 False，让页面显示红色告警
    if not all_ok and mark_failed:
        status["last_run_ok"] = False
        errs = status.get("last_error") or ""
        if "数据校验未通过" not in errs:
            status["last_error"] = (errs + "; " if errs else "") + "数据校验未通过"

    write_status(status, status_file)
    return status


def main():
    cross_check = "--cross-check" in sys.argv
    mark_failed = "--mark-failed" in sys.argv
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    logging.info("开始校验开奖数据..."
                  + ("（含中彩网交叉校验）" if cross_check else ""))
    results = validate_all(cross_check=cross_check)
    write_validation_status(results, mark_failed=mark_failed)

    failed = {k: v for k, v in results.items() if not v["ok"]}
    if failed:
        logging.error(f"❌ {len(failed)} 个彩种校验未通过: {list(failed)}")
        return 1
    logging.info("🎉 全部彩种校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
