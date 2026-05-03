"""CRUD operations for experiments."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from .db import transaction
from .models import Experiment, RunResults


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create(
    env_overrides: Optional[dict] = None,
    code_variant_name: Optional[str] = None,
    run_type: str = "full",
    tags: Optional[list[str]] = None,
    notes: str = "",
    parent_id: Optional[str] = None,
    seed: int = 1337,
    exp_id: Optional[str] = None,
) -> Experiment:
    """Create a new experiment in 'planned' state."""
    eid = exp_id or f"run_{str(uuid.uuid4())[:6]}"
    overrides = env_overrides or {}
    tag_str = ",".join(tags) if tags else ""
    now = _now()

    # Resolve code variant ID
    variant_id = None
    if code_variant_name:
        with transaction() as conn:
            row = conn.execute(
                "SELECT id FROM code_variants WHERE name = ? OR id = ?",
                (code_variant_name, code_variant_name),
            ).fetchone()
            if row:
                variant_id = row["id"]

    # Build full config snapshot by merging defaults with overrides
    config = _build_config(overrides)

    with transaction() as conn:
        conn.execute(
            """INSERT INTO experiments
               (id, parent_id, status, created_at, config_json, env_overrides_json,
                code_variant_id, run_type, seed, notes, tags)
               VALUES (?, ?, 'planned', ?, ?, ?, ?, ?, ?, ?, ?)""",
            (eid, parent_id, now, json.dumps(config), json.dumps(overrides),
             variant_id, run_type, seed, notes, tag_str),
        )

    return get(eid)


def get(exp_id: str) -> Optional[Experiment]:
    """Get a single experiment by ID."""
    with transaction() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
        if not row:
            return None
        exp = Experiment(**{k: row[k] for k in row.keys()})

        # Attach results if they exist
        rrow = conn.execute(
            "SELECT * FROM experiment_results WHERE experiment_id = ?", (exp_id,)
        ).fetchone()
        if rrow:
            exp.results = RunResults(
                val_bpb=rrow["val_bpb"], val_loss=rrow["val_loss"],
                steps=rrow["steps"], ms_per_step=rrow["ms_per_step"],
                artifact_mb=rrow["artifact_mb"],
                submission_mb=rrow["submission_mb"] if "submission_mb" in rrow.keys() else None,
                peak_mem_mb=rrow["peak_mem_mb"],
                training_time_ms=rrow["training_time_ms"], raw_log=rrow["raw_log"] or "",
                extra=json.loads(rrow["extra_json"] or "{}"),
            )
        return exp


def update_status(exp_id: str, status: str) -> None:
    """Update experiment status."""
    ts_field = {"running": "started_at", "completed": "completed_at", "failed": "completed_at"}
    with transaction() as conn:
        conn.execute("UPDATE experiments SET status = ? WHERE id = ?", (status, exp_id))
        if status in ts_field:
            conn.execute(
                f"UPDATE experiments SET {ts_field[status]} = ? WHERE id = ?",
                (_now(), exp_id),
            )


def record_results(exp_id: str, results: RunResults) -> None:
    """Attach results to an experiment and mark it completed."""
    with transaction() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiment_results
               (experiment_id, val_bpb, val_loss, steps, ms_per_step,
                artifact_mb, submission_mb, peak_mem_mb, training_time_ms, raw_log, extra_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (exp_id, results.val_bpb, results.val_loss, results.steps,
             results.ms_per_step, results.artifact_mb, results.submission_mb,
             results.peak_mem_mb,
             results.training_time_ms, results.raw_log, json.dumps(results.extra)),
        )
        conn.execute(
            "UPDATE experiments SET status = 'completed', completed_at = ? WHERE id = ?",
            (_now(), exp_id),
        )


def list_experiments(
    status: Optional[str] = None,
    tags: Optional[str] = None,
    sort_by: str = "created_at",
    limit: int = 50,
) -> list[Experiment]:
    """List experiments with optional filters."""
    query = """
        SELECT e.*, r.val_bpb, r.val_loss, r.steps, r.ms_per_step,
               r.artifact_mb, r.submission_mb, r.peak_mem_mb, r.training_time_ms
        FROM experiments e
        LEFT JOIN experiment_results r ON e.id = r.experiment_id
        WHERE 1=1
    """
    params: list = []
    if status:
        query += " AND e.status = ?"
        params.append(status)
    if tags:
        query += " AND e.tags LIKE ?"
        params.append(f"%{tags}%")

    # Sort by result metric or experiment field
    if sort_by in ("val_bpb", "val_loss", "ms_per_step"):
        query += f" ORDER BY r.{sort_by} ASC NULLS LAST"
    else:
        query += f" ORDER BY e.{sort_by} DESC"
    query += " LIMIT ?"
    params.append(limit)

    with transaction() as conn:
        rows = conn.execute(query, params).fetchall()
        experiments = []
        for row in rows:
            d = {k: row[k] for k in ("id", "parent_id", "status", "created_at",
                 "started_at", "completed_at", "config_json", "env_overrides_json",
                 "code_variant_id", "run_type", "seed", "notes", "tags")}
            exp = Experiment(**d)
            if row["val_bpb"] is not None:
                exp.results = RunResults(
                    val_bpb=row["val_bpb"], val_loss=row["val_loss"],
                    steps=row["steps"], ms_per_step=row["ms_per_step"],
                    artifact_mb=row["artifact_mb"],
                    submission_mb=row["submission_mb"] if "submission_mb" in row.keys() else None,
                    peak_mem_mb=row["peak_mem_mb"],
                    training_time_ms=row["training_time_ms"],
                )
            experiments.append(exp)
        return experiments


def best(n: int = 10, metric: str = "val_bpb") -> list[Experiment]:
    """Top N experiments by metric (lower is better for BPB/loss)."""
    return list_experiments(status="completed", sort_by=metric, limit=n)


def compare(exp_ids: list[str]) -> list[Experiment]:
    """Get multiple experiments for side-by-side comparison."""
    return [get(eid) for eid in exp_ids if get(eid)]


def lineage(exp_id: str) -> list[Experiment]:
    """Walk parent chain to show experiment evolution."""
    chain = []
    current = get(exp_id)
    while current:
        chain.append(current)
        if current.parent_id:
            current = get(current.parent_id)
        else:
            break
    chain.reverse()
    return chain


def _build_config(overrides: dict) -> dict:
    """Build a full config by applying overrides to known defaults.

    Defaults are extracted from the Hyperparameters class in train_gpt.py.
    We store them here so configs are self-contained even if the script changes.
    """
    defaults = {
        "seed": 1337,
        "val_batch_size": 524288,
        "val_loss_every": 1000,
        "train_log_every": 200,
        "iterations": 20000,
        "warmdown_iters": 20000,
        "warmup_steps": 20,
        "train_batch_tokens": 524288,
        "train_seq_len": 1024,
        "eval_seq_len": 1408,
        "eval_stride": 64,
        "max_wallclock_seconds": 600.0,
        "qk_gain_init": 1.5,
        "vocab_size": 1024,
        "num_layers": 11,
        "num_kv_heads": 4,
        "model_dim": 512,
        "num_heads": 8,
        "mlp_mult": 2,
        "tie_embeddings": 1,
        "rope_base": 10000.0,
        "logit_softcap": 30.0,
        "embed_lr": 0.6,
        "head_lr": 0.008,
        "tied_embed_lr": 0.08,
        "tied_embed_init_std": 0.005,
        "matrix_lr": 0.05,
        "scalar_lr": 0.05,
        "muon_momentum": 0.95,
        "muon_backend_steps": 5,
        "muon_momentum_warmup_start": 0.85,
        "muon_momentum_warmup_steps": 500,
        "beta1": 0.9,
        "beta2": 0.95,
        "adam_eps": 1e-8,
        "grad_clip_norm": 1.0,
    }
    # Apply overrides (env var names are uppercase, config keys are lowercase)
    config = dict(defaults)
    for k, v in overrides.items():
        key = k.lower()
        if key in config:
            # Coerce to the same type as the default
            default_val = defaults[key]
            if isinstance(default_val, int):
                config[key] = int(v)
            elif isinstance(default_val, float):
                config[key] = float(v)
            else:
                config[key] = v
        else:
            config[key] = v
    return config
