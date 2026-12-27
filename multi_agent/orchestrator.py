#!/usr/bin/env python3
"""
Spaceship Titanic 跨 CLI 多 Agent 编排器

角色与 CLI / 模型配置：
- 主 Agent   (Main)      : agy -p     | gemini-4-neon-high (Neon)
- 科研 Agent (Research)  : agy -p     | gemini-4-neon-high (Neon)     [可自主召集 subagent]
- 实验 Agent × N (Exp)   : codex exec | gpt-6.3-astra      (Astra)    [可自主召集 subagent，经 PATH 护航防 CPU 阻塞]
- 测评 Agent (Evaluator) : agy -p     | gemini-4-neon-high (Neon)     [可自主召集 subagent]
- 总结 Agent (Summary)   : agy -p     | gemini-4-neon-high (Neon)     [沉淀 lessons.json]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
MA_DIR = PROJ_DIR / "multi_agent"
PROMPTS_DIR = MA_DIR / "prompts"
STATE_DIR = MA_DIR / "state"
LOGS_DIR = MA_DIR / "logs"
GUARD_BIN_DIR = MA_DIR / "bin"

AGY_BIN = os.environ.get("AGY_BIN", str(Path.home() / ".gemini/bin/agy"))
CODEX_BIN = os.environ.get(
    "CODEX_BIN",
    str(Path.home() / ".nvm/versions/node/v24.21.0/bin/codex"),
)
NEON_MODEL = os.environ.get("NEON_MODEL", "gemini-4-neon-high")
EXP_MODEL = os.environ.get("EXP_AGENT_MODEL", "gpt-6.3-astra")
EXP_REASONING_EFFORT = os.environ.get("EXP_REASONING_EFFORT", "high")


def _build_safe_env() -> dict[str, str]:
    env = os.environ.copy()
    nvm_bin = str(Path(CODEX_BIN).parent)
    env["PATH"] = (
        f"{GUARD_BIN_DIR}:{Path.home() / '.gemini/bin'}:{nvm_bin}:"
        f"{Path.home() / 'miniconda3/envs/kaggle/bin'}:{env.get('PATH', '')}"
    )
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "LIGHTGBM_NUM_THREADS",
    ):
        env[var] = "4"
    return env


def run_agy_cli_agent(
    role_tag: str,
    model: str,
    prompt_text: str,
    log_path: Path,
    timeout_sec: int = 480,
) -> tuple[str, int, float]:
    t0 = time.time()
    cmd = [
        AGY_BIN,
        "-p",
        prompt_text,
        "--model",
        model,
        "--mode",
        "auto",
        "--dangerously-skip-permissions",
        "--print-timeout",
        f"{timeout_sec}s",
    ]
    env = _build_safe_env()
    print(f"[Orchestrator] -> Launch AGY   [{role_tag}] model={model} log={log_path.name}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"=== ROLE: {role_tag} | CLI: agy | MODEL: {model} ===\n\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(PROJ_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec + 30,
        )
    elapsed = time.time() - t0
    print(f"[Orchestrator] <- Done   AGY   [{role_tag}] rc={proc.returncode} elapsed={elapsed:.1f}s", flush=True)
    return role_tag, proc.returncode, elapsed


def run_codex_cli_agent(
    role_tag: str,
    model: str,
    prompt_text: str,
    log_path: Path,
    timeout_sec: int = 540,
) -> tuple[str, int, float]:
    t0 = time.time()
    cmd = [
        CODEX_BIN,
        "exec",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{EXP_REASONING_EFFORT}"',
        "-c",
        "notify=[]",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "-C",
        str(PROJ_DIR),
        "-",
    ]
    env = _build_safe_env()
    print(f"[Orchestrator] -> Launch CODEX [{role_tag}] model={model} log={log_path.name}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"=== ROLE: {role_tag} | CLI: codex | MODEL: {model} (effort={EXP_REASONING_EFFORT}) ===\n\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(PROJ_DIR),
            env=env,
            input=prompt_text,
            text=True,
            stdout=lf,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
        )
    elapsed = time.time() - t0
    print(f"[Orchestrator] <- Done   CODEX [{role_tag}] rc={proc.returncode} elapsed={elapsed:.1f}s", flush=True)
    return role_tag, proc.returncode, elapsed


def load_prompt(name: str, **kwargs: object) -> str:
    txt = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    for k, v in kwargs.items():
        txt = txt.replace("{" + k + "}", str(v))
    return txt


def run_round(round_id: int) -> dict:
    prev_round = round_id - 1
    print(f"\n{'=' * 72}\n[Orchestrator] STARTING ROUND {round_id}\n{'=' * 72}", flush=True)

    # 1. 主 Agent 全局规划 (AGY Neon)
    main_plan_prompt = load_prompt("main_plan.md", round_id=round_id, prev_round=prev_round)
    _, rc, _ = run_agy_cli_agent(
        f"round{round_id}_main_plan",
        NEON_MODEL,
        main_plan_prompt,
        LOGS_DIR / f"round_{round_id}_main_plan.log",
        timeout_sec=300,
    )
    brief_path = STATE_DIR / f"round_{round_id}_brief.json"
    if rc != 0 or not brief_path.exists():
        raise RuntimeError(f"Main Agent planning failed for round {round_id} (rc={rc}, brief_exists={brief_path.exists()})")

    # 2. 科研 Agent 提出并行实验提案 (AGY Neon)
    research_prompt = load_prompt("research.md", round_id=round_id, prev_round=prev_round)
    _, rc, _ = run_agy_cli_agent(
        f"round{round_id}_research",
        NEON_MODEL,
        research_prompt,
        LOGS_DIR / f"round_{round_id}_research.log",
        timeout_sec=480,
    )
    proposals_path = STATE_DIR / f"round_{round_id}_proposals.json"
    if rc != 0 or not proposals_path.exists():
        raise RuntimeError(f"Research Agent failed for round {round_id} (rc={rc}, proposals_exists={proposals_path.exists()})")

    proposals_data = json.loads(proposals_path.read_text(encoding="utf-8"))
    proposals = proposals_data.get("proposals", [])
    if not proposals:
        raise RuntimeError(f"No proposals generated in {proposals_path}")

    # 3. 实验 Agent × N 并行执行 (CODEX CLI gpt-6.3-astra，严格限流 max_workers=3)
    print(f"[Orchestrator] Launching {len(proposals)} Experiment CODEX CLI Agents in parallel (model={EXP_MODEL})...", flush=True)
    with ThreadPoolExecutor(max_workers=min(3, len(proposals))) as pool:
        futures = []
        for idx, prop in enumerate(proposals, start=1):
            exp_id = prop["exp_id"]
            script_path = prop["script_path"]
            exp_prompt = load_prompt(
                "experiment.md",
                round_id=round_id,
                worker_idx=idx,
                exp_id=exp_id,
                script_path=script_path,
            )
            futures.append(
                pool.submit(
                    run_codex_cli_agent,
                    f"round{round_id}_exp_{exp_id}",
                    EXP_MODEL,
                    exp_prompt,
                    LOGS_DIR / f"round_{round_id}_exp_{exp_id}.log",
                    540,
                )
            )
        for fut in as_completed(futures):
            role_tag, exp_rc, elapsed = fut.result()
            print(f"[Orchestrator] Parallel CODEX worker finished: {role_tag} rc={exp_rc} ({elapsed:.1f}s)", flush=True)

    # 4. 测评 Agent 独立复核 CV、查泄漏与做集成评估 (AGY Neon)
    eval_prompt = load_prompt("evaluator.md", round_id=round_id)
    _, rc, _ = run_agy_cli_agent(
        f"round{round_id}_evaluator",
        NEON_MODEL,
        eval_prompt,
        LOGS_DIR / f"round_{round_id}_evaluator.log",
        timeout_sec=600,
    )
    eval_path = STATE_DIR / f"round_{round_id}_eval.json"
    if rc != 0 or not eval_path.exists():
        raise RuntimeError(f"Evaluator Agent failed for round {round_id} (rc={rc}, eval_exists={eval_path.exists()})")

    # 5. 总结 Agent 沉淀本轮错误教训到 lessons.json (AGY Neon)
    summary_prompt = load_prompt("summary.md", round_id=round_id)
    _, rc, _ = run_agy_cli_agent(
        f"round{round_id}_summary",
        NEON_MODEL,
        summary_prompt,
        LOGS_DIR / f"round_{round_id}_summary.log",
        timeout_sec=300,
    )
    if rc != 0:
        print(f"[Orchestrator] WARNING: Summary Agent returned rc={rc}", flush=True)

    # 6. 主 Agent 独立验收判断是否交付 (AGY Neon)
    verdict_prompt = load_prompt("main_verdict.md", round_id=round_id)
    _, rc, _ = run_agy_cli_agent(
        f"round{round_id}_main_verdict",
        NEON_MODEL,
        verdict_prompt,
        LOGS_DIR / f"round_{round_id}_main_verdict.log",
        timeout_sec=300,
    )
    verdict_path = STATE_DIR / f"round_{round_id}_verdict.json"
    if rc != 0 or not verdict_path.exists():
        raise RuntimeError(f"Main Verdict Agent failed for round {round_id} (rc={rc})")

    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    print(f"[Orchestrator] Round {round_id} Verdict: deliver={verdict.get('deliver')} | best_ensemble_oof={verdict.get('best_ensemble_oof')}", flush=True)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-round", type=int, default=1)
    parser.add_argument("--max-rounds", type=int, default=2)
    args = parser.parse_args()

    last_verdict = {}
    for r in range(args.start_round, args.max_rounds + 1):
        last_verdict = run_round(r)
        if last_verdict.get("deliver") is True:
            print(f"\n[Orchestrator] FINAL DELIVERY APPROVED AT ROUND {r}!", flush=True)
            break

    print("\n=== FINAL VERDICT ===")
    print(json.dumps(last_verdict, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
