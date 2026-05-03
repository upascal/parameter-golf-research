#!/usr/bin/env python3
"""
Launch an 8xH100 SXM pod on RunPod, upload train_gpt.py, run training, and fetch results.

Usage:
    python launch_runpod.py                    # Full training run
    python launch_runpod.py --quick            # Quick smoke test (50 iters)
    python launch_runpod.py --dry-run          # Just show what would be launched
    python launch_runpod.py --env NUM_LAYERS=10 MATRIX_LR=0.04  # Override hyperparams
"""

from __future__ import annotations

import argparse
import base64
import json
import lzma
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
ENV_FILE = SCRIPT_DIR / ".env"

# Load secrets from .env
def load_env_var(prefix: str) -> str | None:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().strip().splitlines():
            if line.startswith(f"{prefix}="):
                return line.split("=", 1)[1].strip()
    return os.environ.get(prefix)


def load_api_key() -> str:
    key = load_env_var("RUN_POD_API") or load_env_var("RUNPOD_API_KEY")
    if key:
        return key
    print("ERROR: No RunPod API key found. Set RUN_POD_API in .env or RUNPOD_API_KEY env var.")
    sys.exit(1)


def runpod_api(api_key: str, query: str, variables: dict | None = None) -> dict:
    """Make a GraphQL request to RunPod API."""
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    result = subprocess.run(
        ["curl", "-s", "-X", "POST",
         "https://api.runpod.io/graphql",
         "-H", f"Authorization: Bearer {api_key}",
         "-H", "Content-Type: application/json",
         "-d", json.dumps(payload)],
        capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


NETWORK_VOLUMES = {
    "US-MO-1": "v56jfh4901",  # pgolf-data-missouri, 50GB
    "AP-JP-1": "u2elp57p63",  # pgolf-data-japan, 50GB
}
DEFAULT_DATACENTER = "US-MO-1"
NETWORK_VOLUME_ID = NETWORK_VOLUMES[DEFAULT_DATACENTER]  # legacy alias
NETWORK_VOLUME_MOUNT = "/runpod-volume"


def create_pod(api_key: str, name: str, gpu_count: int = 8,
               gpu_type: str = "NVIDIA H100 80GB HBM3",
               template_id: str = "y5cejece4j",
               network_volume_id: str = NETWORK_VOLUME_ID,
               datacenter_id: str | None = None) -> dict:
    """Create a RunPod GPU pod, optionally pinned to a datacenter."""
    query = """
    mutation createPod($input: PodFindAndDeployOnDemandInput!) {
        podFindAndDeployOnDemand(input: $input) {
            id
            name
            desiredStatus
            imageName
            machineId
            machine {
                podHostId
            }
        }
    }
    """
    pod_input: dict = {
        "name": name,
        "templateId": template_id,
        "gpuCount": gpu_count,
        "gpuTypeId": gpu_type,
        "cloudType": "SECURE",
        "startSsh": True,
        "supportPublicIp": True,
        "containerDiskInGb": 50,
        "minVcpuCount": 16,
        "minMemoryInGb": 128,
    }
    if network_volume_id:
        pod_input["networkVolumeId"] = network_volume_id
    else:
        pod_input["volumeInGb"] = 100
    if datacenter_id:
        pod_input["dataCenterId"] = datacenter_id
    return runpod_api(api_key, query, {"input": pod_input})


def get_pod(api_key: str, pod_id: str) -> dict:
    """Get pod status and SSH info."""
    query = """
    query getPod($podId: String!) {
        pod(input: { podId: $podId }) {
            id
            name
            desiredStatus
            lastStatusChange
            runtime {
                uptimeInSeconds
                ports {
                    ip
                    isIpPublic
                    privatePort
                    publicPort
                    type
                }
            }
        }
    }
    """
    return runpod_api(api_key, query, {"podId": pod_id})


def stop_pod(api_key: str, pod_id: str) -> None:
    """Stop a RunPod GPU pod."""
    query = """
    mutation stopPod($input: PodStopInput!) {
        podStop(input: $input) { id desiredStatus }
    }
    """
    result = runpod_api(api_key, query, {"input": {"podId": pod_id}})
    status = result.get("data", {}).get("podStop", {}).get("desiredStatus", "?")
    print(f"Pod {pod_id} → {status}")


def resume_pod(api_key: str, pod_id: str, gpu_count: int = 8) -> dict:
    """Resume a stopped RunPod GPU pod."""
    query = """
    mutation resumePod($input: PodResumeInput!) {
        podResume(input: $input) { id desiredStatus }
    }
    """
    return runpod_api(api_key, query, {"input": {"podId": pod_id, "gpuCount": gpu_count}})


def wait_for_pod(api_key: str, pod_id: str, timeout: int = 600) -> dict:
    """Wait for pod to be running."""
    start = time.time()
    while time.time() - start < timeout:
        result = get_pod(api_key, pod_id)
        pod = result.get("data", {}).get("pod", {})
        runtime = pod.get("runtime")
        if runtime and runtime.get("ports"):
            return pod
        print(f"  Waiting for pod {pod_id}... ({int(time.time() - start)}s)")
        time.sleep(15)
    print(f"ERROR: Pod {pod_id} did not start within {timeout}s")
    sys.exit(1)


def get_ssh_command(pod: dict) -> tuple[str, int]:
    """Extract SSH host and port from pod info."""
    ports = pod.get("runtime", {}).get("ports", [])
    for p in ports:
        if p.get("privatePort") == 22 and p.get("isIpPublic"):
            return p["ip"], p["publicPort"]
    raise RuntimeError("No SSH port found on pod")


def build_run_command(env_overrides: dict[str, str], quick: bool = False, gpu_count: int = 8) -> str:
    """Build the torchrun command with env vars."""
    env_vars = {}
    if quick:
        env_vars.update({
            "ITERATIONS": "50",
            "VAL_LOSS_EVERY": "25",
            "TRAIN_BATCH_TOKENS": "131072",
            "MAX_WALLCLOCK_SECONDS": "300",
            "TRAIN_LOG_EVERY": "5",
        })
    env_vars.update(env_overrides)

    env_str = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env_vars.items())
    cmd = f"{env_str} torchrun --standalone --nproc_per_node={gpu_count} train_gpt.py" if env_str else f"torchrun --standalone --nproc_per_node={gpu_count} train_gpt.py"
    return cmd


def write_temp_train_script(source: str, *, compress: bool, label: str) -> Path:
    """Materialize an experiment variant without mutating local train_gpt.py."""
    if compress:
        compressed = lzma.compress(source.encode("utf-8"), format=lzma.FORMAT_ALONE, preset=9)
        encoded = base64.b85encode(compressed).decode("ascii")
        source = f"import base64,lzma;exec(lzma.decompress(base64.b85decode('{encoded}')))\n"
        suffix = "_train_gpt_submit.py"
    else:
        suffix = "_train_gpt.py"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix=f"{safe_label}_", suffix=suffix, delete=False) as f:
        f.write(source)
        return Path(f.name)


def main():
    parser = argparse.ArgumentParser(description="Launch Parameter Golf training on RunPod")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test (50 iters)")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without executing")
    parser.add_argument("--env", nargs="*", default=[], help="Env var overrides (KEY=VALUE)")
    parser.add_argument("--gpu-count", type=int, default=8, help="Number of GPUs")
    parser.add_argument("--pod-id", type=str, help="Use existing pod instead of creating new one")
    parser.add_argument("--ssh-host", type=str, help="SSH directly to this host (skip pod creation)")
    parser.add_argument("--ssh-port", type=int, default=22, help="SSH port")
    parser.add_argument("--name", type=str, default="pgolf-gpu-opt", help="Pod name")
    parser.add_argument("--no-stop", action="store_true", help="Don't stop the pod after training")
    parser.add_argument("--no-volume", action="store_true", help="Skip network volume (routes to any datacenter, re-downloads data from HF)")
    parser.add_argument("--datacenter", type=str, default=None, help="Target a specific datacenter (e.g. US-MO-1, EUR-IS-3)")
    parser.add_argument("--compress", action="store_true", help="LZMA-compress train_gpt.py before upload (saves ~40KB artifact)")
    parser.add_argument("--experiment", type=str, help="Harness experiment ID — auto-records results to DB after run")
    parser.add_argument("--force-data-redownload", action="store_true",
                        help="Wipe cached fineweb10B_{variant}/ on the pod's data volume before launch — forces fresh HF re-download")
    args = parser.parse_args()

    exp = None
    env_overrides = {}
    if args.experiment:
        from harness import experiment_registry
        exp = experiment_registry.get(args.experiment)
        if exp is None:
            sys.exit(f"error: experiment '{args.experiment}' not found in harness DB")
        env_overrides.update(exp.env_overrides)
        if env_overrides:
            print(f"Loaded env from experiment {args.experiment}: {env_overrides}")

    # CLI --env takes precedence over DB values (ad-hoc overrides on top of experiment config)
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env_overrides[k] = v

    if args.experiment:
        env_overrides.setdefault("RUN_ID", args.experiment)

    run_cmd = build_run_command(env_overrides, quick=args.quick, gpu_count=args.gpu_count)

    use_volume = not getattr(args, 'no_volume', False)
    data_dir = NETWORK_VOLUME_MOUNT if use_volume else "/tmp/parameter-golf/data"
    hf_token = load_env_var("HF_TOKEN") or ""
    hf_env = f"HF_TOKEN={shlex.quote(hf_token)} " if hf_token else ""

    # Derive variant + HF source from VOCAB_SIZE env override. When DATASETS_DIR is
    # explicitly set (e.g. caseops uses a non-default dataset name), derive the variant
    # from its directory basename so the on-pod download path matches train_gpt.py's
    # expected DATASETS_DIR. When MATCHED_FINEWEB_REPO_ID is set, it wins over the
    # vocab→repo lookup so the pod fetches from the right HF repo.
    vocab_size = int(env_overrides.get("VOCAB_SIZE", "8192"))
    if env_overrides.get("DATASETS_DIR"):
        # e.g. ./data/datasets/fineweb10B_sp12288_caseops_v1 -> sp12288_caseops_v1
        variant = Path(env_overrides["DATASETS_DIR"]).name.removeprefix("fineweb10B_")
    else:
        variant = f"sp{vocab_size}"
    # HF repo per variant. sp8192 uses kevclark's public baseline repo;
    # sp12288 uses upascal's (has retokenized shards + manifest).
    variant_repo = env_overrides.get("MATCHED_FINEWEB_REPO_ID") or {
        "sp8192": "kevclark/parameter-golf",
        "sp12288": "upascal/parameter-golf-sp12288",
        "sp12288_caseops_v1": "upascal/parameter-golf-sp12288-caseops",
    }.get(variant, "kevclark/parameter-golf")

    # Pre-seed manifest.json so the download script skips its own HF fetch (which has been
    # resolving to the wrong/empty manifest on fresh pods). Only safe when our local
    # manifest actually contains the requested variant — otherwise let the upstream
    # script fetch the variant's own manifest from HF.
    # Caseops variants (e.g. sp12288_caseops_v1) live in data/manifest_caseops.json
    # because the vanilla manifest.json doesn't list those datasets. Try the caseops
    # manifest first if the variant name contains 'caseops'.
    manifest_candidates = []
    if "caseops" in variant:
        manifest_candidates.append(SCRIPT_DIR / "data" / "manifest_caseops.json")
    manifest_candidates.append(SCRIPT_DIR / "data" / "manifest.json")
    manifest_b64 = ""
    skip_manifest_flag = ""
    for local_manifest in manifest_candidates:
        if not local_manifest.is_file():
            continue
        try:
            manifest_data = json.loads(local_manifest.read_text())
            if any(d.get("name") == f"fineweb10B_{variant}" for d in manifest_data.get("datasets", [])):
                manifest_b64 = base64.b64encode(local_manifest.read_bytes()).decode()
                skip_manifest_flag = " --skip-manifest"
                break
        except (json.JSONDecodeError, OSError):
            continue

    data_ready = f"{data_dir}/datasets/fineweb10B_{variant}/fineweb_train_000000.bin"
    force_wipe = (
        f"echo 'forcing re-download: wiping {data_dir}/datasets/fineweb10B_{variant}/' && "
        f"rm -rf {data_dir}/datasets/fineweb10B_{variant} && "
        if getattr(args, 'force_data_redownload', False) else ""
    )
    download_cmd = (
        f"{force_wipe}"
        f"if [ ! -f {data_ready} ]; then"
        f"  echo '{variant} data not found — downloading from {variant_repo}...' &&"
        f"  {hf_env}MATCHED_FINEWEB_REPO_ID={shlex.quote(variant_repo)} python3 data/cached_challenge_fineweb.py --variant {shlex.quote(variant)}{skip_manifest_flag} &&"
        + (f"  mkdir -p {data_dir}/datasets {data_dir}/tokenizers &&"
           f"  rsync -a data/datasets/fineweb10B_{variant}/ {data_dir}/datasets/fineweb10B_{variant}/ &&"
           f"  rsync -a data/tokenizers/ {data_dir}/tokenizers/ &&"
           f"  echo '{variant} data cached to network volume.'"
           if use_volume else
           f"  echo '{variant} data downloaded to local disk.'")
        + f"; else echo '{variant} data already present.'; fi"
    )
    if use_volume:
        lock_dir = f"{NETWORK_VOLUME_MOUNT}/.locks/fineweb10B_{variant}.lock"
        download_cmd = (
            f"mkdir -p {NETWORK_VOLUME_MOUNT}/.locks && "
            f"while ! mkdir {lock_dir} 2>/dev/null; do "
            f"echo 'waiting for {variant} data cache lock...' && sleep 15; "
            f"done; "
            f"trap 'rmdir {lock_dir} 2>/dev/null || true' EXIT; "
            f"{{ {download_cmd}; }}; status=$?; "
            f"rmdir {lock_dir} 2>/dev/null || true; trap - EXIT; test $status -eq 0"
        )

    # Setup commands to run on the pod
    if manifest_b64:
        # Local manifest contains the requested variant — seed it and use --skip-manifest path
        manifest_seed_cmd = f"mkdir -p data && echo '{manifest_b64}' | base64 -d > data/manifest.json"
    else:
        # Local manifest doesn't have this variant. The github clone ships a sp12288-only
        # manifest.json, which makes cached_challenge_fineweb's local-first lookup fail for
        # other variants. Removing it forces the script to fall through to its HF-download
        # path (MATCHED_FINEWEB_REPO_ID), which has the right manifest for the variant.
        manifest_seed_cmd = "rm -f data/manifest.json"

    # Override the pod-side cached_challenge_fineweb.py with our local copy. The upstream
    # openai/parameter-golf clone ships a strict variant validator that only accepts
    # 'sp<digits>'; our local copy (vendored from the caseops record) also accepts
    # arbitrary 'sp<anything>' suffixes like 'sp12288_caseops_v1'. Backwards-compatible
    # for vanilla variants. Inlined as base64 to avoid a second SSH/scp.
    local_ccf = SCRIPT_DIR / "data" / "cached_challenge_fineweb.py"
    ccf_seed_cmd = ""
    if local_ccf.is_file():
        ccf_b64 = base64.b64encode(local_ccf.read_bytes()).decode()
        ccf_seed_cmd = f"echo '{ccf_b64}' | base64 -d > data/cached_challenge_fineweb.py"

    # Ship lossless_caps.py alongside train_gpt.py — train_gpt.py imports it lazily inside
    # build_sentencepiece_luts when TEXT_TRANSFORM is set. Always seed (no-op for vanilla
    # runs since the import only fires when text_transform is non-empty).
    local_lossless = SCRIPT_DIR / "lossless_caps.py"
    lossless_seed_cmd = ""
    if local_lossless.is_file():
        lossless_b64 = base64.b64encode(local_lossless.read_bytes()).decode()
        lossless_seed_cmd = f"echo '{lossless_b64}' | base64 -d > lossless_caps.py"

    setup_cmds = [
        # Use /tmp instead of /workspace because RunPod's /workspace is on the shared
        # network volume — concurrent pods would race on the parameter-golf checkout
        # and the manifest.json write. /tmp is pod-local so each probe has its own.
        "cd /tmp",
        "if [ ! -d parameter-golf/.git ]; then rm -rf parameter-golf && git clone https://github.com/openai/parameter-golf.git; fi",
        "cd parameter-golf",
        "git pull --ff-only 2>/dev/null || true",
        "pip install --break-system-packages brotli 2>/dev/null || true",
        manifest_seed_cmd,
        *([ccf_seed_cmd] if ccf_seed_cmd else []),
        *([lossless_seed_cmd] if lossless_seed_cmd else []),
        # Auto-download dataset for the selected variant if not already present.
        # Network-volume population is locked so parallel fresh pods do not rsync
        # into the same cache path at the same time.
        download_cmd,
    ]

    train_cmds = [
        "cd /tmp/parameter-golf",
        f"DATA_DIR={data_dir} {run_cmd}",
    ]

    if args.dry_run:
        def _redact(s: str) -> str:
            return re.sub(r"(HF_TOKEN=)\S+", r"\1<redacted>", s)
        print("=== SETUP ===")
        for cmd in setup_cmds:
            print(f"  {_redact(cmd)}")
        print("\n=== TRAINING ===")
        for cmd in train_cmds:
            print(f"  {_redact(cmd)}")
        return

    api_key = load_api_key()
    active_pod_id: str | None = None

    if args.ssh_host:
        ssh_host, ssh_port = args.ssh_host, args.ssh_port
    elif args.pod_id:
        active_pod_id = args.pod_id
        # Try to resume if stopped
        pod_info = get_pod(api_key, active_pod_id)
        status = pod_info.get("data", {}).get("pod", {}).get("desiredStatus", "")
        if status != "RUNNING":
            print(f"Resuming pod {active_pod_id} (was {status})...")
            resume_pod(api_key, active_pod_id, gpu_count=args.gpu_count)
        else:
            print(f"Using existing pod: {active_pod_id}")
        pod = wait_for_pod(api_key, active_pod_id)
        ssh_host, ssh_port = get_ssh_command(pod)
    else:
        # If a volume is in use, the datacenter is determined by which volume we pick.
        # --datacenter (if given) selects the matching volume; otherwise default to US-MO-1.
        if use_volume:
            dc = args.datacenter or DEFAULT_DATACENTER
            if dc not in NETWORK_VOLUMES:
                sys.exit(f"ERROR: no network volume registered for datacenter {dc}. "
                         f"Known: {sorted(NETWORK_VOLUMES)}")
            volume_id = NETWORK_VOLUMES[dc]
            datacenter_id = dc
        else:
            volume_id = None
            datacenter_id = args.datacenter
        print(f"Creating {args.gpu_count}xH100 pod '{args.name}' in {datacenter_id or 'any DC'}"
              f"{' with volume ' + volume_id if volume_id else ''}...")
        result = create_pod(api_key, args.name, gpu_count=args.gpu_count,
                            network_volume_id=volume_id, datacenter_id=datacenter_id)
        pod_data = (result.get("data") or {}).get("podFindAndDeployOnDemand") or {}
        active_pod_id = pod_data.get("id")
        if not active_pod_id:
            print(f"ERROR: Failed to create pod: {json.dumps(result, indent=2)}")
            sys.exit(1)
        print(f"Pod created: {active_pod_id}")
        pod = wait_for_pod(api_key, active_pod_id)
        ssh_host, ssh_port = get_ssh_command(pod)

    print(f"\nSSH: ssh -p {ssh_port} root@{ssh_host}")

    # Wait for SSH daemon to be ready (runpod reports 'running' before sshd is accepting).
    # A healthy host typically accepts SSH within 60s; if not by 90s, the host is likely dead.
    for attempt in range(6):
        r = subprocess.run(
            ["ssh", "-p", str(ssh_port), "-o", "StrictHostKeyChecking=no",
             "-o", "ConnectTimeout=10", f"root@{ssh_host}", "true"],
            capture_output=True, timeout=30
        )
        if r.returncode == 0:
            break
        print(f"  ssh not ready (attempt {attempt + 1}/6, rc={r.returncode}), retrying in 15s...")
        time.sleep(15)
    else:
        print(f"ERROR: SSH to pod never became ready (host {ssh_host} is likely stuck)")
        if active_pod_id:
            stop_pod(api_key, active_pod_id)
        sys.exit(1)

    # SSH options that survive long-running training/eval (sliding-window eval can take 13+ min).
    # Without keepalive, the connection drops mid-eval and launch.py exits before recording
    # results or stopping the pod — orphaning expensive H100 pods.
    ssh_keepalive = ["-o", "ServerAliveInterval=60", "-o", "ServerAliveCountMax=30",
                     "-o", "TCPKeepAlive=yes"]

    latest_log: Path | None = None
    try:
        # Run setup first (clone repo + download data)
        print("\nRunning setup (clone repo + download data)...")
        setup_script = " && ".join(setup_cmds)
        subprocess.run(
            ["ssh", "-p", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
             f"root@{ssh_host}", setup_script],
            check=True
        )

        # Upload train_gpt.py. For registered experiments, upload the saved variant
        # snapshot directly so parallel launches never race on local train_gpt.py.
        train_script = SCRIPT_DIR / "train_gpt.py"
        temp_train_script: Path | None = None
        if args.experiment and exp and exp.code_variant_id:
            from harness import code_manager
            variant_obj = code_manager.get_variant(exp.code_variant_id)
            if variant_obj is None:
                sys.exit(f"error: code variant '{exp.code_variant_id}' not found for experiment {args.experiment}")
            code = variant_obj.full_code.decode() if isinstance(variant_obj.full_code, bytes) else variant_obj.full_code
            temp_train_script = write_temp_train_script(
                code,
                compress=getattr(args, 'compress', False),
                label=args.experiment,
            )
            train_script = temp_train_script
        elif getattr(args, 'compress', False):
            subprocess.run([sys.executable, str(SCRIPT_DIR / "build_submission.py")], check=True)
            train_script = SCRIPT_DIR / "train_gpt_submit.py"
        print(f"\nUploading {train_script.name}...")
        subprocess.run(
            ["scp", "-P", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
             str(train_script), f"root@{ssh_host}:/tmp/parameter-golf/train_gpt.py"],
            check=True
        )
        if temp_train_script is not None:
            temp_train_script.unlink(missing_ok=True)

        # Run training
        print(f"\nStarting training: {run_cmd}")
        train_script_full = " && ".join(train_cmds)
        subprocess.run(
            ["ssh", "-p", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
             f"root@{ssh_host}", train_script_full],
            check=False  # Don't fail on training errors, we want to see output
        )

        # Fetch results
        print("\nFetching results...")
        log_dir = SCRIPT_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        run_id = env_overrides.get("RUN_ID")
        if run_id:
            latest_log = log_dir / f"{run_id}.txt"
            subprocess.run(
                ["scp", "-P", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
                 f"root@{ssh_host}:/tmp/parameter-golf/logs/{run_id}.txt",
                 str(latest_log)],
                check=False
            )
            subprocess.run(
                ["scp", "-P", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
                 f"root@{ssh_host}:/tmp/parameter-golf/final_model.int6.ptz",
                 str(log_dir / f"{run_id}.final_model.int6.ptz")],
                check=False
            )
        else:
            subprocess.run(
                ["scp", "-P", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
                 f"root@{ssh_host}:/tmp/parameter-golf/logs/*",
                 str(log_dir / "")],
                check=False
            )
            subprocess.run(
                ["scp", "-P", str(ssh_port), "-o", "StrictHostKeyChecking=no", *ssh_keepalive,
                 f"root@{ssh_host}:/tmp/parameter-golf/final_model.int6.ptz",
                 str(SCRIPT_DIR)],
                check=False
            )
    finally:
        # Record results from whatever log we managed to fetch (best-effort, even on failure)
        if args.experiment and latest_log is not None and latest_log.is_file():
            print(f"\nRecording results from {latest_log.name} → experiment {args.experiment}")
            try:
                from harness.result_parser import parse_log
                from harness import experiment_registry
                results = parse_log(latest_log.read_text())
                experiment_registry.record_results(args.experiment, results)
                bpb = f"{results.val_bpb:.4f}" if results.val_bpb else "?"
                artifact = f"{results.artifact_mb:.2f}MB" if results.artifact_mb else "?"
                print(f"  ✓ Recorded: val_bpb={bpb}, steps={results.steps}, artifact={artifact}")
            except Exception as e:
                print(f"  ✗ Failed to record results: {e}")
                print(f"  You can manually import with: python -m harness run import-log {args.experiment} {latest_log}")
        elif args.experiment:
            print(f"\nNo log fetched for {args.experiment} — results not recorded")

        # Auto-stop pod to save costs (always, unless --no-stop)
        if active_pod_id and not args.no_stop:
            print(f"\nStopping pod {active_pod_id}...")
            try:
                stop_pod(api_key, active_pod_id)
            except Exception as e:
                print(f"  ✗ Failed to stop pod {active_pod_id}: {e}")
                print(f"  Stop manually: python -c \"from launch import load_api_key, stop_pod; stop_pod(load_api_key(), '{active_pod_id}')\"")

    print("\nDone! Check logs/ for training output.")


if __name__ == "__main__":
    main()
