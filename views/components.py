import streamlit as st
import pandas as pd
import os
import logging
from config import LOTTERY_CONFIG
from funcs.update_status import STATUS_FILE, read_status, format_timestamp

# --- 指标自适应字号 -------------------------------------------------------
# st.metric 的数值字号固定为 2.25rem(36px)，不随窗口缩放变化，
# 窄列时会被裁成 "450,203..." 这样带省略号的残缺文本。
# 这里做两件事：
#   1) 用 CSS Grid 让指标随窗口宽度自动换行，而不是把 4 个指标挤在一行里互相压缩；
#   2) 用 CSS 容器查询(100cqi)按每个值的实际渲染宽度把字号缩放到刚好放得下。

# Source Sans Pro 在 font-weight 400 下的单字符宽度(单位: em)，由浏览器实测标定
_CHAR_ADVANCE = {
    "0": 0.4970, "1": 0.4970, "2": 0.4970, "3": 0.4970, "4": 0.4970,
    "5": 0.4970, "6": 0.4970, "7": 0.4970, "8": 0.4970, "9": 0.4970,
    ",": 0.2492, ".": 0.2492, ":": 0.2492, "-": 0.3109, "/": 0.3505,
    "%": 0.8245, " ": 0.2485,
}
# 兜底宽度：ASCII 常用字母按 0.55em 估算
_DEFAULT_ADVANCE = 0.55
# 中日韩字符为全角，1em
_CJK_ADVANCE = 1.0

# 数值字号的上下限（rem）：上限与 Streamlit 默认的 2.25rem 一致，
# 下限保证缩到最窄时仍然可读
_METRIC_VALUE_MAX_REM = 2.25
_METRIC_VALUE_MIN_REM = 1.0
# 网格轨道的最小宽度（px）：中等宽度下两列并排，宽度不足时换行成单列。
# 轨道变窄时字号会由容器查询自动缩小，因此这里不必按最长的金额取值。
_METRIC_TRACK_MIN_PX = 150
# 安全余量，避免因字体渲染舍入导致最后一两个字符被裁掉
_FIT_SAFETY = 1.03


def _text_advance_em(text: str) -> float:
    """估算一段文本在 Source Sans 下的渲染宽度（单位: em）。"""
    total = 0.0
    for ch in text:
        if ch in _CHAR_ADVANCE:
            total += _CHAR_ADVANCE[ch]
        elif ord(ch) > 0x2E80:  # CJK 及全角标点
            total += _CJK_ADVANCE
        else:
            total += _DEFAULT_ADVANCE
    return total


def _fit_font_size_css(key: str, value: str) -> str:
    """为单个指标生成随容器宽度自适应的字号 CSS。

    借助 `container-type: inline-size` + `100cqi`，字号会随列宽实时变化：
    宽屏时保持 Streamlit 默认大小，窗口收窄时按比例缩小，直到文字刚好放得下。
    """
    value_em = max(_text_advance_em(value), 0.1) * _FIT_SAFETY
    return f"""
    .st-key-{key} {{
        container-type: inline-size;
    }}
    .st-key-{key} [data-testid="stMetricValue"] {{
        font-size: clamp(
            {_METRIC_VALUE_MIN_REM}rem,
            calc((100cqi - 4px) / {value_em:.4f}),
            {_METRIC_VALUE_MAX_REM}rem
        );
    }}
    /* 标签保持默认字号，放不下时换行显示，而不是被截断成 "本期销..." */
    .st-key-{key} [data-testid="stMetricLabel"],
    .st-key-{key} [data-testid="stMetricLabel"] .stMarkdownEllipsis,
    .st-key-{key} [data-testid="stMetricLabel"] p {{
        white-space: normal;
        overflow-wrap: break-word;
    }}
    .st-key-{key} [data-testid="stMetricLabel"] .stMarkdownEllipsis {{
        overflow: visible;
        text-overflow: clip;
    }}
    """


def _render_responsive_metric(label: str, value: str, key: str) -> str:
    """渲染一个自适应字号的指标，并返回对应的 CSS。"""
    with st.container(key=key):
        st.metric(label, value)
    return _fit_font_size_css(key, value)


def _render_metric_grid(metric_items) -> None:
    """渲染自适应指标网格。

    `metric_items` 为 (label, value, key) 序列。使用 CSS Grid 的
    `repeat(auto-fit, minmax(...))`：窗口够宽时一行排开，宽度不足时自动换行，
    不会出现 4 个指标互相挤压到只剩几十像素的情况。
    """
    css_rules = []
    with st.container(key="metrics_grid"):
        for label, value, key in metric_items:
            css_rules.append(_render_responsive_metric(label, value, key))
    grid_css = f"""
    .st-key-metrics_grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax({_METRIC_TRACK_MIN_PX}px, 1fr));
        gap: 0.75rem 1.5rem;
        margin-bottom: 0.25rem;
    }}
    .st-key-metrics_grid > div {{
        min-width: 0;
    }}
    """
    st.html("<style>" + grid_css + "".join(css_rules) + "</style>")


@st.cache_data
def load_raw_csv_bytes(lottery_name: str, mtime: float = 0.0):
    """Loads raw CSV file bytes and record count for download."""
    config = LOTTERY_CONFIG.get(lottery_name)
    if not config:
        return None, 0, ""
    file_path = config.get("data_file")
    if not file_path or not os.path.exists(file_path):
        logging.error(f"Raw CSV file not found: {file_path}")
        return None, 0, ""
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        line_count = data.count(b'\n')
        record_count = max(0, line_count - 1) if line_count > 0 else 0
        file_name = f"{lottery_name}_历史开奖数据.csv"
        return data, record_count, file_name
    except Exception as e:
        logging.error(f"Error reading CSV for {lottery_name}: {e}")
        return None, 0, ""

def render_download_button(lottery_name: str, key: str = "btn_download", label: str = None, use_container_width: bool = False):
    """Renders a download button for the specified lottery's historical CSV data."""
    config = LOTTERY_CONFIG.get(lottery_name)
    if not config:
        st.button("暂无数据", disabled=True, key=key, use_container_width=use_container_width)
        return
    file_path = config.get("data_file")
    mtime = os.path.getmtime(file_path) if file_path and os.path.exists(file_path) else 0.0
    csv_bytes, record_count, download_file_name = load_raw_csv_bytes(lottery_name, mtime)
    
    if not csv_bytes:
        st.button(f"未找到 {lottery_name} 历史数据", disabled=True, key=key, use_container_width=use_container_width)
        return

    button_label = label or f"📥 下载{lottery_name}历史数据 ({record_count}期 CSV)"
    return st.download_button(
        label=button_label,
        data=csv_bytes,
        file_name=download_file_name,
        mime="text/csv",
        key=key,
        use_container_width=use_container_width,
        help=f"点击直接下载【{lottery_name}】全量历史开奖数据文件（共 {record_count} 期，CSV 格式）"
    )

@st.cache_data
def load_full_data(lottery_name, mtime: float = 0.0):
    """Loads matching data for the selected lottery type (limited to 100 for performance).

    `mtime` 作为缓存键的一部分：当定时任务更新了 CSV 后，
    文件修改时间变化会触发缓存失效，页面即可显示最新开奖数据。
    """
    config = LOTTERY_CONFIG.get(lottery_name)
    if not config: return pd.DataFrame()
    file_path = config["data_file"]
    try:
        if not os.path.exists(file_path):
            logging.error(f"File not found: {file_path}")
            return pd.DataFrame()
            
        df = pd.read_csv(file_path)
        column_mapping = {}
        if 'issue' in df.columns: column_mapping['issue'] = '期号'
        if 'openTime' in df.columns: column_mapping['openTime'] = '开奖日期'
        if 'period' in df.columns: column_mapping['period'] = '期号'
        if 'saleMoney' in df.columns: column_mapping['saleMoney'] = '本期销售金额'
        if 'prizePoolMoney' in df.columns: column_mapping['prizePoolMoney'] = '奖池累计金额'
        if column_mapping: df = df.rename(columns=column_mapping)
        if '期号' in df.columns:
            df['期号'] = df['期号'].astype(str).str.replace(r'\.0$', '', regex=True)
            if '开奖日期' in df.columns:
                df['开奖日期'] = pd.to_datetime(df['开奖日期'], errors='coerce')
                df = df.sort_values(['开奖日期', '期号'], ascending=[False, False])
            else:
                df = df.sort_values('期号', ascending=False)
        return df.head(100)
    except Exception as e:
        logging.error(f"Error loading {lottery_name}: {e}")
        return pd.DataFrame()

def render_sidebar(config):
    st.sidebar.divider()
    st.sidebar.subheader("📊 分析期数")
    period = st.sidebar.slider("分析期数", 5, 100, 30, 5, label_visibility="collapsed")

    from funcs.ai_helper import get_brand_models
    st.sidebar.divider()
    st.sidebar.subheader("🤖 AI 助手配置")
    brand_models = get_brand_models()
    ai_brand = st.sidebar.selectbox("AI 模型品牌", list(brand_models.keys()), index=0)
    ai_model = st.sidebar.selectbox("具体模型选择", brand_models[ai_brand], index=0)

    st.session_state.ai_brand = ai_brand
    st.session_state.ai_model = ai_model

    # 侧边栏最下方：最后数据更新时间
    render_update_time_footer()

    return period

def render_update_time_footer():
    """在左侧栏最下方显示「最后数据更新时间」。

    状态由 `request_data_update.py` 写入 `data/update_status.json`。
    显示内容：状态圆点 + 最后更新时间；悬停提示各彩种最新期号。
    """
    status = read_status(STATUS_FILE)
    last_success_at = status.get("last_success_at")
    last_run_at = status.get("last_run_at")
    last_run_ok = status.get("last_run_ok")

    # 尚未运行过更新脚本
    if not last_success_at and not last_run_at:
        st.sidebar.divider()
        st.sidebar.caption("🕒 数据更新时间：尚未初始化")
        return

    # 以「最后一次成功」为准；若最近一次运行失败，用红点提示
    if last_success_at:
        shown_at = last_success_at
        ok = True if last_run_ok is None else bool(last_run_ok)
    else:
        shown_at = last_run_at
        ok = False

    dot = "🟢" if ok else "🔴"
    label = format_timestamp(shown_at) or "未知"

    # 悬停提示：各彩种最新期号 + 校验结果 + 失败原因
    tip_lines = []
    for name, info in (status.get("lotteries") or {}).items():
        issue = info.get("issue")
        issue_txt = str(issue) if issue else "无"
        mark = "" if info.get("validation_ok", True) else " ⚠"
        tip_lines.append(f"{name}: {issue_txt}{mark}")

    # 校验未通过的彩种单独列出
    validation_errors = status.get("validation_errors") or {}
    if validation_errors:
        tip_lines.append("校验未通过: " + ", ".join(validation_errors.keys()))
    if status.get("last_error"):
        tip_lines.append(f"最近错误: {status['last_error']}")
    help_text = " | ".join(tip_lines) if tip_lines else "暂无详情"

    st.sidebar.divider()
    st.sidebar.caption(f"{dot} 最后更新 {label}", help=help_text)

def render_metrics(df, config):
    if df.empty: return
    row = df.iloc[0]
    st.subheader("最新开奖信息")

    # 顶部指标独占一整行（不再挤在半宽列里），并使用自适应网格：
    # 宽屏一行排开，窗口收窄时自动换行，同时字号随列宽缩放，数字始终完整。
    display_date = str(row['开奖日期'])
    if ' ' in display_date: display_date = display_date.split(' ')[0]
    elif 'T' in display_date: display_date = display_date.split('T')[0]

    metric_items = [("期号", str(row['期号']), "metric_issue"),
                    ("开奖日期", display_date, "metric_date")]
    if '本期销售金额' in row and not pd.isna(row['本期销售金额']):
        metric_items.append(("本期销售金额", f"{float(row['本期销售金额']):,.0f}", "metric_sale"))
    if '奖池累计金额' in row and not pd.isna(row['奖池累计金额']):
        metric_items.append(("奖池累计金额", f"{float(row['奖池累计金额']):,.0f}", "metric_pool"))

    _render_metric_grid(metric_items)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        balls_html = ""
        for i in range(1, config['red_count']+1):
            col = f"{config['red_col_prefix']}{i}"
            if col in df.columns and pd.notna(row[col]):
                balls_html += f'<div class="lottery-ball red-ball">{int(row[col])}</div>'
        
        bcols = []
        if config['has_blue']:
            prefix = config.get('blue_col_name', '蓝球')
            if config['blue_count'] == 1:
                found = False
                for p in [prefix, '蓝球', '篮球']:
                    if p in df.columns:
                        bcols.append(p)
                        found = True
                        break
            else:
                for i in range(1, config['blue_count'] + 1):
                    found = False
                    for p in [prefix, '蓝球', '篮球']:
                        cname = f"{p}{i}"
                        if cname in df.columns:
                            bcols.append(cname)
                            found = True
                            break
            
            for c in bcols:
                if pd.notna(row[c]):
                    balls_html += f'<div class="lottery-ball blue-ball">{int(row[c])}</div>'
        st.markdown(balls_html, unsafe_allow_html=True)

    with col_right:
        prize_cols = [c for c in df.columns if c.endswith('注数') and not c.endswith('追加注数')]
        if prize_cols:
            st.markdown("##### 🏆 中奖详情")
            kl8_mode = None
            if config['code'] == 'kl8':
                modes = ["选一", "选二", "选三", "选四", "选五", "选六", "选七", "选八", "选九", "选十"]
                kl8_mode = st.pills("玩法选择", modes, selection_mode="single", default="选十")
            
            std_prize_map = {
                'ssq': ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "福运奖"],
                'dlt': ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖", "八等奖", "九等奖"],
                'd3': ["单选", "组三", "组六"], 'pl3': ["直选", "组选三", "组选六"], 'pl5': ["直选"],
                'qlc': ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖", "福运奖"],
                'xqxc': ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "福运奖"]
            }
            p_order = std_prize_map.get(config['code'], ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖"])
            sorted_prizes = []
            for p in p_order:
                if f"{p}注数" in df.columns: sorted_prizes.append(p)
            for c in prize_cols:
                p = c.replace('注数', '')
                if p not in sorted_prizes: sorted_prizes.append(p)

            p_data = []
            for p in sorted_prizes:
                if kl8_mode and not p.startswith(kl8_mode): continue
                num = row.get(f"{p}注数", 0)
                money = row.get(f"{p}奖金", 0)
                if num > 0 or money > 0 or p in p_order:
                    item = {"奖项": p, "中奖注数": int(num) if pd.notna(num) else 0, "单注奖金": int(float(money)) if pd.notna(money) else 0}
                    # 只有超级大乐透支持追加投注
                    if config['code'] == 'dlt':
                        if f"{p}追加注数" in df.columns:
                            item["追加注数"] = int(row.get(f"{p}追加注数", 0)) if pd.notna(row.get(f"{p}追加注数")) else 0
                            item["追加奖金"] = int(float(row.get(f"{p}追加奖金", 0))) if pd.notna(row.get(f"{p}追加奖金")) else 0
                    p_data.append(item)
            if p_data:
                df_display = pd.DataFrame(p_data)
                st.dataframe(df_display.style.format("{:,.0f}", subset=[c for c in ["中奖注数", "单注奖金", "追加注数", "追加奖金"] if c in df_display.columns]), hide_index=True, use_container_width=True)
    st.markdown("---")
