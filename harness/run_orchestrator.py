"""Queue and launch experiments via launch_runpod.py."""
from __future__ import annotations

import subprocess
import sys
from typing import Optional

from .config import LAUNCH_SCRIPT
from . import experiment_registry


def launch(
    exp_id: str,
    probe: bool = False,
    pod_id: Optional[str] = None,
    ssh_host: Optional[str] = None,
    ssh_port: int = 22,
    dry_run: bool = False,
) -> Optional[str]:
    """Launch an experiment via launch_runpod.py.

    1. Build the launch command with env overrides
    2. Execute and capture output
    3. Let launch.py fetch the exact experiment log and store results

    Returns the raw log output, or None on failure.
    """
    exp = experiment_registry.get(exp_id)
    if not exp:
        print(f"Experiment '{exp_id}' not found")
        return None

    # Build command
    cmd = [sys.executable, str(LAUNCH_SCRIPT), "--experiment", exp_id]

    if probe:
        cmd.append("--quick")
    if dry_run:
        cmd.append("--dry-run")
    if pod_id:
        cmd.extend(["--pod-id", pod_id])
    if ssh_host:
        cmd.extend(["--ssh-host", ssh_host, "--ssh-port", str(ssh_port)])

    # Add env overrides. launch.py also loads the experiment config; keeping
    # these here preserves the old dry-run display and lets CLI values win.
    overrides = exp.env_overrides
    if overrides:
        cmd.append("--env")
        cmd.extend(f"{k}={v}" for k, v in overrides.items())

    print(f"Command: {' '.join(cmd)}")

    if dry_run:
        subprocess.run(cmd)
        return None

    # Mark as running
    experiment_registry.update_status(exp_id, "running")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=900,  # 15-min timeout
        )
        log_text = result.stdout + "\n" + result.stderr

        if result.returncode != 0:
            experiment_registry.update_status(exp_id, "failed")
            print(f"Run failed with exit code {result.returncode}")
            return log_text

        exp = experiment_registry.get(exp_id)
        results = exp.results if exp else None
        if results:
            print(f"Run complete. val_bpb={results.val_bpb}, steps={results.steps}")
        else:
            print("Run complete, but no results were recorded")
        return log_text

    except subprocess.TimeoutExpired:
        experiment_registry.update_status(exp_id, "failed")
        print("Run timed out (15 min)")
        return None
    except Exception as e:
        experiment_registry.update_status(exp_id, "failed")
        print(f"Run failed: {e}")
        return None


def import_log(exp_id: str, log_path: str) -> None:
    """Parse an existing log file and attach results to an experiment."""
    from pathlib import Path
    from .result_parser import parse_log
    log_text = Path(log_path).read_text()
    results = parse_log(log_text)
    experiment_registry.record_results(exp_id, results)
    print(f"Imported results for {exp_id}: val_bpb={results.val_bpb}")
