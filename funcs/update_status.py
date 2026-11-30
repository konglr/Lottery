"""数据更新状态读写。

`request_data_update.py` 在每次运行后写入 `data/update_status.json`，
记录每个彩种的最新期号与本次运行的成功/失败状态；
Streamlit 侧边栏（`views/components.py`）读取该文件展示「最后更新时间」。

该模块不依赖 streamlit，可被任意脚本单独导入。
"""

import json
import os
import tempfile
from datetime import datetime

# 项目根目录（本文件位于 <root>/funcs/update_status.py）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STATUS_FILE = os.path.join(PROJECT_ROOT, "data", "update_status.json")

# 状态文件结构版本，便于后续字段演进
SCHEMA_VERSION = 1


def _now_iso():
    """返回本地时间的 ISO8601 字符串（精确到秒）。"""
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def read_status(status_file=STATUS_FILE):
    """读取状态文件；文件缺失或损坏时返回一个安全的空结构。"""
    default = {
        "version": SCHEMA_VERSION,
        "last_success_at": None,
        "last_run_at": None,
        "last_run_ok": None,
        "last_error": None,
        "lotteries": {},
    }
    if not status_file or not os.path.exists(status_file):
        return default
    try:
        with open(status_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default
    except (OSError, json.JSONDecodeError):
        return default

    merged = dict(default)
    merged.update(data)
    merged.setdefault("lotteries", {})
    return merged


def write_status(status, status_file=STATUS_FILE):
    """原子写入状态文件，避免读取方读到写了一半的 JSON。"""
    directory = os.path.dirname(status_file)
    if directory:
        os.makedirs(directory, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".update_status_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, status_file)
    except Exception:
        # 清理临时文件，避免残留
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def build_status(results, ok, error=None, last_success_at=None):
    """根据本次运行结果构造状态字典。

    参数:
        results: {彩种名: {"issue": 最新期号, "updated": bool, "error": str|None}}
        ok: 本次整体是否成功
        error: 整体错误信息
        last_success_at: 上一次成功的时间（ISO 字符串），成功时会被本次时间覆盖
    """
    now = _now_iso()
    return {
        "version": SCHEMA_VERSION,
        "last_run_at": now,
        "last_success_at": now if ok else last_success_at,
        "last_run_ok": bool(ok),
        "last_error": error,
        "lotteries": results or {},
        "validation_ok": True,
        "validation_errors": {},
    }


def format_timestamp(iso_string):
    """把 ISO 字符串格式化为 `YYYY-MM-DD HH:MM`；无法解析时原样返回。"""
    if not iso_string:
        return None
    try:
        dt = datetime.fromisoformat(iso_string)
    except (TypeError, ValueError):
        return str(iso_string)
    return dt.strftime("%Y-%m-%d %H:%M")
