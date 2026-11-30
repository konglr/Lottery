"""多数据源的开奖数据抓取。

背景
----
原始数据源 `jc.zhcw.com`（中彩网）前面挂了 WAF（uewaf.com），
会主动断开来自 GitHub Actions runner（AWS/Azure IP 段）的连接；
`www.cwl.gov.cn`（福彩官网）与 `webapi.sporttery.cn`（体彩官网）
同样对云主机 IP 返回 403 / 567。实测 Ubuntu / ARM / macOS / Windows
四类 runner 均被拦截。

因此云端 CI 改用 `data.17500.cn` 的纯文本历史数据文件作为数据源：
该站点位于国内、无 WAF 拦截，实测在 GitHub runner 上可正常访问，
覆盖全部 8 个彩种，字段与本项目 CSV 结构一一对应。

各彩种 TXT 的字段布局（由原始数据与本项目历史 CSV 逐条比对确认）::

    双色球   期号 日期 红1..红6 蓝 出球顺序红1..红6 销售额 奖池 一..六等奖(注数,奖金) 福运奖(注数,奖金)
    福彩3D   期号 日期 红1..红3 [5 个额外字段] 销售额 单选/组选三/组选六(注数,奖金)
    七乐彩   期号 日期 红1..红7 蓝 销售额 奖池 一..七等奖(注数,奖金)
    快乐8    期号 日期 红1..红20 销售额 奖池 39 个奖级(注数,奖金)
    大乐透   期号 日期 红1..红5 蓝1..蓝2 出球顺序7个 销售额 奖池 一..七等奖(注数,奖金) 追加奖级
    排列三   期号 日期 红1..红3 销售额 直选/组选三/组选六(注数,奖金)
    排列五   期号 日期 红1..红5 销售额 直选(注数,奖金)
    七星彩   期号 日期 红1..红6 蓝 销售额 奖池 一..六等奖(注数,奖金)

本模块输出的 DataFrame 列与项目既有 CSV 对齐，可直接覆盖写入。
"""

import logging
import re
import time

import pandas as pd
import requests

# 17500 数据站点（国内，无 WAF 拦截）
BASE_DATA_URL = "https://data.17500.cn"
BASE_GETDATA_URL = "https://www.17500.cn/getData"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

TIMEOUT = 30
RETRIES = 3
RETRY_BACKOFF = 3


class FieldSpec:
    """描述一个彩种在 17500 TXT 中的字段布局。

    属性:
        code: 17500 站点使用的彩种代码（ssq / 7lc / 7xc / p3 ...）
        red_count: 红球个数
        blue_count: 蓝球个数
        order_ball_count: 「出球顺序」号码个数（0 表示没有该段）
        skip_after_balls: 号码之后、金额之前需要跳过的字段个数
        has_pool: 是否包含奖池金额
        prize_tiers: 奖级名称列表，按 17500 中的先后顺序
        award_etc_map: 奖级 -> awardEtc 代码（用于还原 winnerDetails）
        extra_prize_tiers: 追加奖级（大乐透），紧跟在基础奖级之后
    """

    def __init__(self, code, red_count, blue_count, prize_tiers,
                 order_ball_count=0, skip_after_balls=0, has_pool=True,
                 award_etc_map=None, extra_prize_tiers=None, remark_overrides=None,
                 issue_style="full"):
        self.code = code
        self.red_count = red_count
        self.blue_count = blue_count
        self.order_ball_count = order_ball_count
        self.skip_after_balls = skip_after_balls
        self.prize_tiers = prize_tiers
        self.has_pool = has_pool
        self.award_etc_map = award_etc_map or {}
        self.extra_prize_tiers = extra_prize_tiers or []
        # 奖级 -> winnerDetails 中使用的 remark（与中彩网接口保持一致）
        self.remark_overrides = remark_overrides or {}
        # 期号格式：
        #   'full'  -> 7 位 YYYYNNN（福彩：2026136）
        #   'short' -> 5 位 YYNNN  （体彩：26136）
        self.issue_style = issue_style


# 快乐8 各奖级在 17500 中的排列顺序
# 该顺序由 17500 原始数据与本项目历史 CSV 逐对比对确认得出。
KL8_TIER_ORDER = [
    "选十中十", "选十中九", "选十中八", "选十中七", "选十中六", "选十中五", "选十全不中",
    "选九中九", "选九中八", "选九中七", "选九中六", "选九中五", "选九中四", "选九全不中",
    "选八中八", "选八中七", "选八中六", "选八中五", "选八中四", "选八全不中",
    "选七中七", "选七中六", "选七中五", "选七中四", "选七全不中",
    "选六中六", "选六中五", "选六中四", "选六中三",
    "选五中五", "选五中四", "选五中三",
    "选四中四", "选四中三", "选四中二",
    "选三中三", "选三中二",
    "选二中二", "选一中一",
]

_CN_NUM = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
           "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}


def _kl8_award_etc(tier):
    """快乐8 奖级 -> awardEtc 代码（x{选数}z{中出数}，全不中为 x{n}z0）。"""
    m = re.match(r"^选(.)中(.)", tier)
    if not m:
        return ""
    pick = _CN_NUM.get(m.group(1), "")
    hit = _CN_NUM.get(m.group(2), "0")
    return f"x{pick}z{hit}"


# 各彩种的字段规格
FIELD_SPECS = {
    "双色球": FieldSpec(
        "ssq", red_count=6, blue_count=1,
        prize_tiers=["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "福运奖"],
        order_ball_count=6, has_pool=True,
        award_etc_map={"一等奖": "1", "二等奖": "2", "三等奖": "3", "四等奖": "4",
                       "五等奖": "5", "六等奖": "6", "福运奖": "7"},
    ),
    "福彩3D": FieldSpec(
        "3d", red_count=3, blue_count=0,
        skip_after_balls=5, has_pool=False,
        prize_tiers=["单选", "组选三", "组选六"],
        award_etc_map={"单选": "1", "组选三": "2", "组选六": "3"},
    ),
    "七乐彩": FieldSpec(
        "7lc", red_count=7, blue_count=1,
        prize_tiers=["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖"],
        has_pool=True,
        award_etc_map={"一等奖": "1", "二等奖": "2", "三等奖": "3", "四等奖": "4",
                       "五等奖": "5", "六等奖": "6", "七等奖": "7"},
    ),
    "快乐8": FieldSpec(
        "kl8", red_count=20, blue_count=0,
        prize_tiers=KL8_TIER_ORDER, has_pool=True,
    ),
    "超级大乐透": FieldSpec(
        "dlt", red_count=5, blue_count=2,
        prize_tiers=["一等奖", "二等奖", "三等奖", "四等奖", "五等奖",
                     "六等奖", "七等奖", "八等奖", "九等奖"],
        order_ball_count=7, has_pool=True, issue_style="short",
        award_etc_map={"一等奖": "1", "二等奖": "2", "三等奖": "3", "四等奖": "4",
                       "五等奖": "5", "六等奖": "6", "七等奖": "7", "八等奖": "8",
                       "九等奖": "9"},
        extra_prize_tiers=["一等奖", "二等奖", "三等奖", "四等奖", "五等奖"],
    ),
    "排列三": FieldSpec(
        "p3", red_count=3, blue_count=0,
        prize_tiers=["直选", "组选三", "组选六"], has_pool=False, issue_style="short",
        award_etc_map={"直选": "1", "组选三": "2", "组选六": "3"},
        # 中彩网原始 remark 用「组选3 / 组选6」，此处保持一致
        remark_overrides={"组选三": "组选3", "组选六": "组选6"},
    ),
    "排列五": FieldSpec(
        "p5", red_count=5, blue_count=0,
        prize_tiers=["直选"], has_pool=False, issue_style="short",
        award_etc_map={"直选": "1"},
    ),
    "七星彩": FieldSpec(
        "7xc", red_count=6, blue_count=1,
        prize_tiers=["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖"],
        has_pool=True, issue_style="short",
        award_etc_map={"一等奖": "1", "二等奖": "2", "三等奖": "3", "四等奖": "4",
                       "五等奖": "5", "六等奖": "6"},
    ),
}


def _normalize_issue(issue_str, spec):
    """把 17500 的期号统一成本项目 CSV 使用的格式。

    17500 的体彩数据（dlt/p3/p5/7xc）用 7 位 YYYYNNN（如 2026137），
    而本项目 CSV 里存的是 5 位 YYNNN（如 26137）。
    不做转换会导致同一期被当成两期，导致 CSV 行数翻倍。
    """
    s = str(issue_str).strip()
    if spec.issue_style == "short" and len(s) == 7 and s.startswith("20"):
        return s[2:]
    return s


def _candidate_urls(spec):
    """该彩种所有可能的下载地址（按优先级）。

    实测：`data.17500.cn` 提供 ssq/3d/7lc/kl8/dlt/7xc 的 `_asc.txt`，
    而 p3/p5 只在 `www.17500.cn/getData/` 下提供 `.TXT`。
    """
    return [
        f"{BASE_DATA_URL}/{spec.code}_asc.txt",
        f"{BASE_GETDATA_URL}/{spec.code}.TXT",
        f"{BASE_DATA_URL}/{spec.code}.txt",
    ]


def _to_number(text):
    """把 '1,234.00' / '12' 转为 float；'-' 等无效值返回 None。"""
    if text is None:
        return None
    text = text.replace(",", "").strip()
    if text in ("", "-", "--"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _format_number(value):
    """把数值格式化为原始字符串（供 winnerDetails 使用）。"""
    if value is None:
        return ""
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def fetch_raw_text(spec, session=None):
    """下载某个彩种的原始 TXT 内容。"""
    own_session = session is None
    session = session or requests.Session()
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}

    try:
        last_error = None
        for url in _candidate_urls(spec):
            for attempt in range(RETRIES):
                try:
                    resp = session.get(url, headers=headers, timeout=TIMEOUT)
                    resp.raise_for_status()
                    resp.encoding = resp.apparent_encoding or "utf-8"
                    text = resp.text
                    # 校验：第一行应以「期号 日期」开头，否则不是数据文件
                    first = next((l for l in text.splitlines() if l.strip()), "")
                    if re.match(r"^\d{4,7}\s+\d{4}-\d{2}-\d{2}", first.strip()):
                        logging.info(f"📥 {spec.code} 数据源: {url}")
                        return text
                    last_error = f"响应不是数据文件 (url={url})"
                    break  # 换下一个候选地址
                except requests.HTTPError as e:
                    status = e.response.status_code if e.response is not None else None
                    if status in (404, 403):
                        # 该地址不存在或被拒，直接换下一个候选地址，不做无谓重试
                        last_error = f"HTTP {status} ({url})"
                        logging.info(f"↪️ {url} 返回 {status}，尝试下一个数据源")
                        break
                    last_error = str(e)
                    logging.warning(f"⚠️ 抓取 {url} 失败 (第 {attempt + 1} 次): {e}")
                    if attempt < RETRIES - 1:
                        time.sleep(RETRY_BACKOFF * (attempt + 1))
                except requests.RequestException as e:
                    last_error = str(e)
                    logging.warning(f"⚠️ 抓取 {url} 失败 (第 {attempt + 1} 次): {e}")
                    if attempt < RETRIES - 1:
                        time.sleep(RETRY_BACKOFF * (attempt + 1))
        raise RuntimeError(f"所有数据源均失败: {last_error}")
    finally:
        if own_session:
            session.close()


def _build_winner_details(spec, record):
    """根据解析出的奖级数据构造 winnerDetails 字符串。

    格式与中彩网接口一致，`request_process_all_data.parse_awards()` 依赖它
    来还原各奖级的「注数」「奖金」列（含大乐透追加奖）。
    """
    items = []
    for tier in spec.prize_tiers:
        num = record.get(f"{tier}注数")
        money = record.get(f"{tier}奖金")
        if spec.code == "kl8":
            award_etc = _kl8_award_etc(tier)
        else:
            award_etc = spec.award_etc_map.get(tier, "")
        items.append({
            "awardEtc": award_etc,
            "baseBetWinner": {
                "remark": spec.remark_overrides.get(tier, tier),
                "awardNum": _format_number(num),
                "awardMoney": _format_number(money),
                "totalMoney": "",
            },
            "addToBetWinner": "",
            "addToBetWinner2": "",
            "addToBetWinner3": "",
        })
    return str(items)


def parse_txt(text, spec):
    """把 17500 的 TXT 内容解析成 DataFrame。

    输出列与项目既有 CSV 对齐：issue / openTime / 红球1..N / 蓝球1..M /
    saleMoney / prizePoolMoney / winnerDetails。
    """
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("<"):
            continue
        parts = line.split()
        if len(parts) < 2 or not re.match(r"^\d{4,7}$", parts[0]):
            continue

        idx = 0
        issue = _normalize_issue(parts[idx], spec); idx += 1
        open_time = parts[idx]; idx += 1

        reds = []
        for _ in range(spec.red_count):
            reds.append(parts[idx]); idx += 1
        blues = []
        for _ in range(spec.blue_count):
            blues.append(parts[idx]); idx += 1
        idx += spec.order_ball_count  # 跳过「出球顺序」号码
        idx += spec.skip_after_balls

        record = {"issue": issue, "openTime": open_time}
        for i, r in enumerate(reds, start=1):
            record[f"红球{i}"] = int(r)
        if spec.blue_count == 1:
            record["蓝球"] = int(blues[0])
        else:
            for i, b in enumerate(blues, start=1):
                record[f"蓝球{i}"] = int(b)

        if idx < len(parts):
            record["saleMoney"] = _to_number(parts[idx]); idx += 1
        if spec.has_pool:
            if idx < len(parts):
                record["prizePoolMoney"] = _to_number(parts[idx]); idx += 1

        # 奖级：(注数, 奖金) 成对出现
        for tier in spec.prize_tiers:
            if idx >= len(parts):
                break
            num = _to_number(parts[idx]); idx += 1
            money = _to_number(parts[idx]) if idx < len(parts) else None
            idx += 1
            record[f"{tier}注数"] = num if num is not None else 0.0
            record[f"{tier}奖金"] = money if money is not None else 0.0

        record["winnerDetails"] = _build_winner_details(spec, record)
        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df["issue"] = df["issue"].astype(int)
        df = df.sort_values("issue", ascending=False).reset_index(drop=True)
    return df


def fetch_lottery(lottery_name, session=None):
    """抓取并解析单个彩种的全部历史数据。返回 DataFrame。"""
    spec = FIELD_SPECS.get(lottery_name)
    if spec is None:
        raise KeyError(f"未知的彩种: {lottery_name}")
    text = fetch_raw_text(spec, session=session)
    df = parse_txt(text, spec)
    if df.empty:
        raise RuntimeError(f"{lottery_name} 解析结果为空")
    logging.info(f"✅ {lottery_name} 解析到 {len(df)} 期数据，最新期号 {df['issue'].max()}")
    return df


def fetch_all(lotteries=None, session=None):
    """批量抓取多个彩种。返回 {彩种名: DataFrame}。"""
    own_session = session is None
    session = session or requests.Session()
    try:
        out = {}
        for name in (lotteries or FIELD_SPECS.keys()):
            out[name] = fetch_lottery(name, session=session)
        return out
    finally:
        if own_session:
            session.close()
