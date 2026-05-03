"""Parse train_gpt.py stdout/log output for structured metrics."""
from __future__ import annotations

import re
from .models import RunResults


def parse_log(log_text: str) -> RunResults:
    """Extract metrics from train_gpt.py output. Fails gracefully on missing fields."""
    r = RunResults(raw_log=log_text)

    # Final validation BPB (last occurrence wins — it's the post-quantization roundtrip value)
    # Pattern: "val_bpb:1.1797" or "val_bpb: 1.1797"
    for m in re.finditer(r"val_bpb[:\s]+([0-9]+\.[0-9]+)", log_text):
        r.val_bpb = float(m.group(1))

    # Final validation loss
    for m in re.finditer(r"val_loss[:\s]+([0-9]+\.[0-9]+)", log_text):
        r.val_loss = float(m.group(1))

    # Steps completed — "stopping_early: ... step: 4874/20000" or last "step:N/M" line
    # Use last occurrence to avoid matching "loop_warmup_step: 1/20"
    for m in re.finditer(r"(?:^|\s)step[:\s]+(\d+)/(\d+)", log_text):
        r.steps = int(m.group(1))

    # Average ms/step — "step_avg:60.32ms" (last occurrence)
    for m in re.finditer(r"step_avg[:\s]+([0-9]+\.?[0-9]*)(?:ms)?", log_text):
        r.ms_per_step = float(m.group(1))

    # Peak memory — "peak memory allocated: 12693 MiB"
    m = re.search(r"peak memory allocated[:\s]+(\d+)\s*MiB", log_text)
    if m:
        r.peak_mem_mb = float(m.group(1))

    # Quantized model size — "Serialized model quantized+brotli: 15995114 bytes"
    m = re.search(r"Serialized model quantized\S*[:\s]+(\d+)\s*bytes", log_text)
    if m:
        r.artifact_mb = int(m.group(1)) / 1_000_000  # SI MB

    # Total submission size (code + quant model) — "Total submission size quantized+brotli: 16013561 bytes"
    # This is what the 16.0 MB cap applies to.
    m = re.search(r"Total submission size\s+\S+[:\s]+(\d+)\s*bytes", log_text)
    if m:
        r.submission_mb = int(m.group(1)) / 1_000_000  # SI MB

    # Training time — "train_time: 588052ms" or "train_time:602817ms"
    # Must match the ms suffix to avoid grabbing "train_time: 7.6m" per-step lines
    for m in re.finditer(r"train_time[:\s]+(\d+)ms", log_text):
        r.training_time_ms = float(m.group(1))

    # Fallback: derive ms/step from training_time / steps
    if r.ms_per_step is None and r.steps and r.training_time_ms:
        r.ms_per_step = round(r.training_time_ms / r.steps, 2)

    return r
