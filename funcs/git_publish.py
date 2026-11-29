"""数据文件更新后的 Git 发布（commit + push）。

`request_data_update.py` 更新完 CSV 后调用 `publish_data_changes()`，
把 8 个彩种的数据文件和状态文件提交并推送到远端，
这样 Streamlit Cloud 才会自动重新部署，页面上的数据与更新时间才是最新的。

只暂存本模块显式列出的文件，绝不使用 `git add -A`，
避免把 `.DS_Store`、编辑器配置等无关改动一起提交。
"""

import logging
import os
import subprocess
import time

# 数据更新脚本需要提交的路径（相对于仓库根目录）
LOTTERY_DATA_GLOBS = [
    "data/双色球_lottery_data.csv",
    "data/福彩3D_lottery_data.csv",
    "data/七乐彩_lottery_data.csv",
    "data/快乐8_lottery_data.csv",
    "data/超级大乐透_lottery_data.csv",
    "data/排列三_lottery_data.csv",
    "data/排列五_lottery_data.csv",
    "data/七星彩_lottery_data.csv",
    "data/update_status.json",
]

# 锁文件路径，防止手动运行与定时任务并发写 git
LOCK_FILE = ".lottery_update.lock"


def _run_git(args, cwd, timeout=180):
    """执行一条 git 命令，返回 (returncode, stdout, stderr)。"""
    try:
        proc = subprocess.run(
            ["git"] + args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return 1, "", f"git 命令超时: {' '.join(args)}"
    except Exception as e:  # pragma: no cover - 防御性
        return 1, "", f"git 命令异常: {e}"


def _acquire_lock(cwd):
    """尝试获取更新锁；已存在锁时返回 False（说明已有任务在跑）。"""
    path = os.path.join(cwd, LOCK_FILE)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return True
    except FileExistsError:
        # 陈旧锁（进程已退出但文件残留）超过 6 小时则清理后重试
        try:
            if os.path.getmtime(path) < time.time() - 6 * 3600:
                os.remove(path)
                return _acquire_lock(cwd)
        except OSError:
            pass
        return False
    except OSError:
        return True  # 无法创建锁时放行，避免因权限问题阻断更新


def _release_lock(cwd):
    try:
        os.remove(os.path.join(cwd, LOCK_FILE))
    except OSError:
        pass


def publish_data_changes(project_root, commit_message=None, branch="main"):
    """提交并推送数据文件。

    返回字典: {"committed": bool, "pushed": bool, "message": str}
    """
    result = {"committed": False, "pushed": False, "message": ""}

    if not os.path.isdir(os.path.join(project_root, ".git")):
        result["message"] = "不是 git 仓库，跳过提交"
        logging.warning(result["message"])
        return result

    if not _acquire_lock(project_root):
        result["message"] = "已有更新任务在运行，跳过本次提交"
        logging.warning(result["message"])
        return result

    try:
        rc, _, err = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], project_root)
        if rc != 0:
            result["message"] = f"无法读取当前分支: {err}"
            logging.error(result["message"])
            return result

        # 只暂存数据文件
        existing = [
            p for p in LOTTERY_DATA_GLOBS
            if os.path.exists(os.path.join(project_root, p))
        ]
        if not existing:
            result["message"] = "没有找到可提交的数据文件"
            logging.warning(result["message"])
            return result

        rc, _, err = _run_git(["add"] + existing, project_root)
        if rc != 0:
            result["message"] = f"git add 失败: {err}"
            logging.error(result["message"])
            return result

        # 暂存区为空说明没有变化
        rc, staged, _ = _run_git(["diff", "--cached", "--name-only"], project_root)
        if rc == 0 and not staged.strip():
            result["message"] = "数据无变化，无需提交"
            logging.info(result["message"])
            return result

        msg = commit_message or "chore: 自动更新开奖数据"
        rc, _, err = _run_git(["commit", "-m", msg], project_root)
        if rc != 0:
            result["message"] = f"git commit 失败: {err}"
            logging.error(result["message"])
            return result

        result["committed"] = True
        logging.info(f"✅ 已提交数据更新: {msg}")

        rc, _, err = _run_git(["push", "origin", branch], project_root, timeout=300)
        if rc != 0:
            result["message"] = f"git push 失败: {err}"
            logging.error(result["message"])
            return result

        result["pushed"] = True
        result["message"] = "已推送至远端"
        logging.info("✅ 数据已推送至远端，Streamlit Cloud 将自动重新部署")
        return result

    finally:
        _release_lock(project_root)
