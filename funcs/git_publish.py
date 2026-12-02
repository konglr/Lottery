"""数据文件更新后的 Git 发布（commit + push）。

`request_data_update.py` 更新完 CSV 后调用 `publish_data_changes()`，
把 8 个彩种的数据文件和状态文件提交并推送到远端，
这样 Streamlit Cloud 才会自动重新部署，页面上的数据与更新时间才是最新的。

只暂存本模块显式列出的文件，绝不使用 `git add -A`，
避免把 `.DS_Store`、编辑器配置等无关改动一起提交。

推送前先与远端对齐
------------------
本地与 GitHub Actions 都会向同一批 CSV 追加最新期号，双方各自 commit 后
分支就会分叉，直接 `git push` 必然被拒（non-fast-forward）。
而且两边都在文件顶部插入新行，普通 `git merge` 也会产生内容冲突。

因此这里的流程是：

  1. `git fetch origin <branch>`，拿到远端最新提交；
  2. 若远端有本地没有的新提交 → 先尝试标准 merge；冲突时对数据文件
     按「期号取并集」合并（见 `funcs/csv_union.py`），把两边新增的期号
     都保留下来；
  3. 提交合并结果后再 push。

这样本地更新与云端定时更新可以任意顺序发生，都不会丢数据。
"""

import logging
import os
import subprocess
import time

from funcs.csv_union import merge_conflicting_files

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


def _read_git_blob(cwd, rev_path):
    """读取 `git show <rev>:<path>` 的原始字节；失败返回 None。

    用二进制读取，避免 `.strip()` 之类的处理改动 CSV 内容。
    """
    try:
        proc = subprocess.run(
            ["git", "show", rev_path],
            cwd=cwd,
            capture_output=True,
            timeout=180,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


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


def _merge_with_remote(project_root, remote_ref):
    """把远端分支合并进当前分支，数据文件按期号取并集。

    返回 (是否成功, 说明信息)。
    """
    # 远端有本地没有的提交吗？
    rc, out, err = _run_git(
        ["rev-list", "--left-right", "--count", f"{remote_ref}...HEAD"], project_root
    )
    if rc != 0:
        return False, f"无法比较本地与远端: {err}"
    parts = out.split()
    if len(parts) != 2:
        return False, f"无法解析远端差异: {out}"
    remote_only, _local_only = int(parts[0]), int(parts[1])
    if remote_only == 0:
        return True, "远端没有新提交，无需合并"

    logging.info(f"↪️ 远端有 {remote_only} 个新提交，先合并再推送")

    # 先尝试标准 merge；冲突时对数据文件做并集合并
    rc, _, err = _run_git(["merge", "--no-edit", remote_ref], project_root)
    if rc == 0:
        logging.info("✅ 已合并远端提交")
        return True, f"已合并远端 {remote_only} 个提交"

    rc, conflicted, _ = _run_git(
        ["-c", "core.quotepath=false", "diff", "--name-only", "--diff-filter=U"],
        project_root,
    )
    if rc != 0:
        _run_git(["merge", "--abort"], project_root)
        return False, f"合并失败且无法列出冲突文件: {err}"

    resolved = []
    unresolvable = []
    for rel in [p for p in conflicted.splitlines() if p.strip()]:
        basename = os.path.basename(rel)
        # 冲突时工作区里是带冲突标记的内容，必须分别从两个提交取原始版本
        ours_blob = _read_git_blob(project_root, f"HEAD:{rel}")
        theirs_blob = _read_git_blob(project_root, f"{remote_ref}:{rel}")
        if ours_blob is None or theirs_blob is None:
            unresolvable.append(rel)
            continue
        try:
            ours_text = ours_blob.decode("utf-8-sig")
            theirs_text = theirs_blob.decode("utf-8-sig")
        except UnicodeDecodeError:
            unresolvable.append(rel)
            continue

        merged = merge_conflicting_files(ours_text, theirs_text, basename)
        if merged is None:
            unresolvable.append(rel)
            continue

        target = os.path.join(project_root, rel)
        with open(target, "w", encoding="utf-8-sig", newline="") as f:
            f.write(merged)
        rc_a, _, err_a = _run_git(["add", rel], project_root)
        if rc_a != 0:
            unresolvable.append(rel)
            continue
        resolved.append(rel)
        logging.info(f"   ↪️ 已按期号合并 {basename}")

    if unresolvable:
        _run_git(["merge", "--abort"], project_root)
        return False, f"以下文件无法自动合并: {unresolvable}"

    rc_c, _, err_c = _run_git(["commit", "--no-edit"], project_root)
    if rc_c != 0:
        _run_git(["merge", "--abort"], project_root)
        return False, f"合并提交失败: {err_c}"

    logging.info(f"✅ 已合并远端提交（{len(resolved)} 个数据文件按期号取并集）")
    return True, f"已合并远端 {remote_only} 个提交"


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

        # 推送前先与远端对齐，避免 non-fast-forward 被拒
        rc, _, err = _run_git(["fetch", "origin", branch], project_root, timeout=300)
        if rc != 0:
            result["message"] = f"git fetch 失败: {err}"
            logging.error(result["message"])
            return result

        remote_ref = f"origin/{branch}"
        merged, merge_msg = _merge_with_remote(project_root, remote_ref)
        if not merged:
            result["message"] = f"合并远端失败: {merge_msg}"
            logging.error(result["message"])
            return result
        if merge_msg != "远端没有新提交，无需合并":
            logging.info(f"🔀 {merge_msg}")

        rc, _, err = _run_git(["push", "origin", f"HEAD:{branch}"], project_root, timeout=300)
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
