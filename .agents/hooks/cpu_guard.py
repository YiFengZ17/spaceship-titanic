#!/usr/bin/env python3
"""
Antigravity PreToolUse CPU Guard Hook
防止多 CLI Agent 并行训练时发生 OpenMP 线程过载自旋锁死 (Thread Oversubscription) 与 CPU 阻塞：
1. 拦截代码写入中危险的 n_jobs=-1 / thread_count=-1 / nthread=-1
2. 对运行 Python / 训练脚本的命令自动注入线程预算环境变量与 nice 降权
3. 实时检测系统 1 分钟负载与并发训练进程数，超阈值时主动拒绝并提示退避
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

MAX_THREADS_PER_JOB = 4
MAX_CONCURRENT_TRAIN_PROCS = 4
LOAD_RATIO_LIMIT = 0.90

THREAD_ENV_PREFIX = (
    f"OMP_NUM_THREADS={MAX_THREADS_PER_JOB} "
    f"OPENBLAS_NUM_THREADS={MAX_THREADS_PER_JOB} "
    f"MKL_NUM_THREADS={MAX_THREADS_PER_JOB} "
    f"NUMEXPR_NUM_THREADS={MAX_THREADS_PER_JOB} "
    f"VECLIB_MAXIMUM_THREADS={MAX_THREADS_PER_JOB} "
    f"LIGHTGBM_NUM_THREADS={MAX_THREADS_PER_JOB} "
    "nice -n 5 "
)

UNBOUNDED_THREADS_RE = re.compile(
    r"""(?:\b(?:n_jobs|thread_count|nthread|num_threads)\s*=\s*-1\b|["'](?:n_jobs|thread_count|nthread|num_threads)["']\s*:\s*-1\b)"""
)

TRAIN_CMD_RE = re.compile(r"\b(?:python|python3|pytest)\b")


def count_active_ml_python_procs() -> int:
    """快速扫描 /proc 统计当前正在跑本项目的 python 实验进程数。"""
    count = 0
    proc_root = Path("/proc")
    if not proc_root.exists():
        return 0
    my_pid = str(os.getpid())
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or entry.name == my_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            continue
        if "spaceship-titanic" in cmdline and "python" in cmdline and "cpu_guard.py" not in cmdline:
            count += 1
    return count


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_write_or_edit(args: dict) -> dict:
    # 兼容不同工具参数命名 (Content/Replacement/Edits/content/new_string)
    path_str = str(args.get("Path") or args.get("path") or args.get("file_path") or "")
    if path_str and not path_str.endswith(".py"):
        return {"decision": "allow"}

    blobs: list[str] = []
    for k in ("Content", "Replacement", "content", "new_string", "text"):
        v = args.get(k)
        if isinstance(v, str):
            blobs.append(v)
    edits = args.get("Edits") or args.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for k in ("Replacement", "replacement", "new_string"):
                    if isinstance(item.get(k), str):
                        blobs.append(item[k])

    combined = "\n".join(blobs)
    if UNBOUNDED_THREADS_RE.search(combined):
        return {
            "decision": "deny",
            "reason": (
                f"CPU Guard Hook 拦截：检测到无限制线程配置 (-1)。"
                f"多 Agent 并行时严禁使用 n_jobs=-1 / thread_count=-1 / nthread=-1，"
                f"请显式限制为 <= {MAX_THREADS_PER_JOB}。"
            ),
        }
    return {"decision": "allow"}


def handle_run_command(args: dict) -> dict:
    cmd_key = None
    for k in ("CommandLine", "command", "cmd"):
        if isinstance(args.get(k), str):
            cmd_key = k
            break
    if not cmd_key:
        return {"decision": "allow"}

    cmd = args[cmd_key]

    # 1. 拦截命令行内联无限制线程配置
    if UNBOUNDED_THREADS_RE.search(cmd) and "cpu_guard.py" not in cmd:
        return {
            "decision": "deny",
            "reason": (
                f"CPU Guard Hook 拦截：命令中包含无限制线程参数 (-1)。"
                f"请改为 <= {MAX_THREADS_PER_JOB} 后重试。"
            ),
        }

    # 2. 对非 python/训练命令直接放行
    if not TRAIN_CMD_RE.search(cmd) or "cpu_guard.py" in cmd:
        return {"decision": "allow"}

    # 3. 实时负载与并发进程门控
    nproc = os.cpu_count() or 8
    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = 0.0
    active_procs = count_active_ml_python_procs()

    if active_procs >= MAX_CONCURRENT_TRAIN_PROCS:
        return {
            "decision": "deny",
            "reason": (
                f"CPU Guard Hook 限流：当前已有 {active_procs} 个项目 Python 训练进程在运行"
                f"（上限 {MAX_CONCURRENT_TRAIN_PROCS}），请稍等或减少并行数后重试。"
            ),
        }

    if load1 > nproc * LOAD_RATIO_LIMIT:
        return {
            "decision": "deny",
            "reason": (
                f"CPU Guard Hook 限流：系统 1 分钟负载 {load1:.2f} 超过阈值 "
                f"{nproc * LOAD_RATIO_LIMIT:.2f} (nproc={nproc})，请稍后重试以防 CPU 阻塞。"
            ),
        }

    # 4. 自动注入线程上限与 nice 降权（幂等）
    if "OMP_NUM_THREADS=" not in cmd and not cmd.lstrip().startswith("export "):
        rewritten = f"export {THREAD_ENV_PREFIX.replace(' nice -n 5 ', '')}; nice -n 5 {cmd}"
        # 如果命令包含换行或管道，包裹为子 shell 保证环境变量生效
        if "\n" in cmd or ";" in cmd or "&&" in cmd or "|" in cmd:
            rewritten = (
                f"OMP_NUM_THREADS={MAX_THREADS_PER_JOB} "
                f"OPENBLAS_NUM_THREADS={MAX_THREADS_PER_JOB} "
                f"MKL_NUM_THREADS={MAX_THREADS_PER_JOB} "
                f"NUMEXPR_NUM_THREADS={MAX_THREADS_PER_JOB} "
                f"LIGHTGBM_NUM_THREADS={MAX_THREADS_PER_JOB} "
                f"bash -c {json.dumps(cmd)}"
            )
        return {
            "decision": "allow",
            "overwrite": {cmd_key: rewritten},
        }

    return {"decision": "allow"}


def main() -> None:
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
    except Exception:
        emit({"decision": "allow"})
        return

    tool_call = data.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "").lower()
    args = tool_call.get("args") or {}

    if tool_name in ("write_file", "edit_file", "replace_file_content", "multi_replace_file_content"):
        emit(handle_write_or_edit(args))
    elif tool_name in ("run_command", "run_shell_command", "bash"):
        emit(handle_run_command(args))
    else:
        emit({"decision": "allow"})


if __name__ == "__main__":
    main()
