"""Run the T11 training sweep locally, preserving each completed trial."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase4_cpu_t11"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ("refspatialvae", "cellina_mlp", "cellina_gat")


def status(**values):
    values["updated_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = OUT / "status.json.tmp"
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    temporary.replace(OUT / "status.json")


def logged(module, log, env, *args):
    with log.open("a", encoding="utf-8") as stream:
        return subprocess.run([sys.executable, "-u", "-m", module, *args], cwd=ROOT,
                              env=env, stdout=stream, stderr=subprocess.STDOUT).returncode


def train(env):
    for model in MODELS:
        batch_size = "16" if model == "cellina_gat" else "32"
        for penalty in ("0.1", "1.0", "5.0"):
            command = [
                sys.executable, "-u", "-m", "src.train_t11", "--device", "cpu",
                "--model", model, "--penalty", penalty, "--batch-size", batch_size,
                "--inputs", "t11_mouse2_inputs.npz",
                "--reference-dir", "outputs/phase4_colab/refspatialvae_mouse2",
                "--run-dir", str(OUT),
            ]
            log = OUT / f"{model}_{penalty}.log"
            status(state="training", model=model, penalty=penalty, log=str(log))
            with log.open("a", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                status(state="failed", model=model, penalty=penalty, log=str(log), exit_code=result.returncode)
                return result.returncode
    return 0


def evaluate(env):
    for model in MODELS:
        log = OUT / f"evaluate_{model}.log"
        status(state="evaluating", model=model, log=str(log))
        code = logged(
            "src.evaluate_t11", log, env, "--model", model, "--device", "cpu",
            "--batch-size", "16" if model == "cellina_gat" else "32",
            "--inputs", "t11_mouse2_inputs.npz", "--run-dir", str(OUT),
            "--reference-dir", "outputs/phase4_colab/refspatialvae_mouse2",
            "--fit-dir", "outputs/phase4_colab",
        )
        if code:
            status(state="evaluation_failed", model=model, log=str(log), exit_code=code)
            return code
    log = OUT / "summary.log"
    code = logged("src.summarize_t11", log, env, "--run-dir", str(OUT))
    if code:
        status(state="summary_failed", log=str(log), exit_code=code)
        return code
    report = json.loads((OUT / "t11_gate.json").read_text())
    status(state="complete", gate_passed=report["gate_passed"], log=str(log))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-pid", type=int, help="Wait for the already running training launcher")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
               NUMBA_CACHE_DIR=str(OUT / "numba_cache"))
    if args.after_pid:
        import psutil
        try:
            psutil.Process(args.after_pid).wait()
        except psutil.NoSuchProcess:
            pass
        original_status = json.loads((OUT / "status.json").read_text())
        if original_status["state"] != "training_complete_evaluation_pending":
            return original_status.get("exit_code", 1) or 1
    else:
        code = train(env)
        if code:
            return code
    return evaluate(env)


if __name__ == "__main__":
    raise SystemExit(main())
