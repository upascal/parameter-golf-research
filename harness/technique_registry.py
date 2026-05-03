"""Catalog of known optimization techniques with metadata and interaction tracking."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from .db import transaction
from .models import Technique


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def add(
    name: str,
    category: str = "",
    description: str = "",
    expected_bpb_delta: Optional[float] = None,
    implementation_status: str = "not_started",
    code_snippet: str = "",
    interaction_notes: str = "",
    source_url: str = "",
) -> Technique:
    """Register a new technique."""
    tid = str(uuid.uuid4())[:8]
    now = _now()
    with transaction() as conn:
        conn.execute(
            """INSERT INTO techniques
               (id, name, category, expected_bpb_delta, implementation_status,
                description, code_snippet, interaction_notes, source_url, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (tid, name, category, expected_bpb_delta, implementation_status,
             description, code_snippet, interaction_notes, source_url, now),
        )
    return Technique(
        id=tid, name=name, category=category, expected_bpb_delta=expected_bpb_delta,
        implementation_status=implementation_status, description=description,
        code_snippet=code_snippet, interaction_notes=interaction_notes,
        source_url=source_url, created_at=now,
    )


def get(name_or_id: str) -> Optional[Technique]:
    """Get a technique by name or ID."""
    with transaction() as conn:
        row = conn.execute(
            "SELECT * FROM techniques WHERE name = ? OR id = ?",
            (name_or_id, name_or_id),
        ).fetchone()
        if not row:
            return None
        return Technique(**dict(row))


def update(name_or_id: str, **fields) -> None:
    """Update technique fields."""
    t = get(name_or_id)
    if not t:
        raise ValueError(f"Technique '{name_or_id}' not found")
    allowed = {"category", "expected_bpb_delta", "implementation_status",
               "description", "code_snippet", "interaction_notes", "source_url"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    with transaction() as conn:
        conn.execute(
            f"UPDATE techniques SET {set_clause} WHERE id = ?",
            (*updates.values(), t.id),
        )


def list_techniques(
    category: Optional[str] = None,
    status: Optional[str] = None,
) -> list[Technique]:
    """List techniques with optional filters."""
    query = "SELECT * FROM techniques WHERE 1=1"
    params: list = []
    if category:
        query += " AND category = ?"
        params.append(category)
    if status:
        query += " AND implementation_status = ?"
        params.append(status)
    query += " ORDER BY name"
    with transaction() as conn:
        rows = conn.execute(query, params).fetchall()
        return [Technique(**dict(r)) for r in rows]


def technique_results(name: str) -> list[dict]:
    """All experiments tagged with this technique and their BPB results."""
    t = get(name)
    if not t:
        return []
    with transaction() as conn:
        rows = conn.execute(
            """SELECT e.id, e.tags, r.val_bpb, r.val_loss, r.ms_per_step
               FROM experiment_techniques et
               JOIN experiments e ON et.experiment_id = e.id
               LEFT JOIN experiment_results r ON e.id = r.experiment_id
               WHERE et.technique_id = ?
               ORDER BY r.val_bpb ASC NULLS LAST""",
            (t.id,),
        ).fetchall()
        return [dict(r) for r in rows]


def link_experiment(exp_id: str, technique_name: str) -> None:
    """Link an experiment to a technique."""
    t = get(technique_name)
    if not t:
        raise ValueError(f"Technique '{technique_name}' not found")
    with transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO experiment_techniques (experiment_id, technique_id) VALUES (?, ?)",
            (exp_id, t.id),
        )


def seed_techniques() -> int:
    """Pre-seed the registry with known techniques from Parameter Golf research."""
    techniques = [
        ("XSA", "architecture", -0.03, "tested",
         "Cross-sequence attention. XSA-all outperforms XSA-4. Universal in top submissions.",
         "TTT+XSA hurts performance. EMA needs XSA."),
        ("TTT", "eval", -0.05, "not_started",
         "Test-time training. Score-first variant is legal. Multi-pass pushes toward 1.05 BPB.",
         "TTT+XSA hurts. Full GPTQ+XSA captures equivalent gains without TTT."),
        ("EMA", "optimizer", -0.01, "not_started",
         "Exponential moving average of weights. Used in several top submissions.",
         "EMA without XSA fails."),
        ("Muon", "optimizer", -0.05, "tested",
         "Orthogonal SGD with momentum via Newton-Schulz. 2x sample efficient vs AdamW.",
         "Foundational — every top submission uses Muon."),
        ("QAT", "quantization", -0.01, "not_started",
         "Quantization-aware training. Late QAT in final warmdown phase.",
         "Pairs well with GPTQ. Three-stage pipeline: QuaRot + late-QAT + final GPTQ untested."),
        ("GPTQ", "quantization", -0.02, "not_started",
         "Post-training quantization. Int6/int5 highest leverage for fitting more params in 16MB.",
         "Standard in all competitive submissions. Int6 most common."),
        ("Depth Recurrence", "architecture", -0.03, "not_started",
         "4 blocks x 6 loops = 24 effective layers from 4 parameter blocks. Most underexplored.",
         "Per-iteration LoRA experts add minimal params. Highest-leverage architectural technique."),
        ("Hash Embeddings", "architecture", -0.01, "not_started",
         "EngramLite hash embeddings. Reduces embedding parameter count.",
         "Used in frontier submissions (mikeapedia 1.1086 BPB)."),
        ("Sliding Window Eval", "eval", -0.005, "tested",
         "Evaluate at longer sequence lengths with sliding window and stride.",
         "Currently using eval_seq_len=1408, eval_stride=64."),
        ("NTK RoPE Scaling", "architecture", -0.005, "tested",
         "Scale RoPE base frequency for longer eval sequences without retraining.",
         "Used with sliding window eval at 1.375x train seq length."),
        ("CUDA Graphs", "kernel", -0.0, "not_started",
         "Capture and replay CUDA kernel launch sequences. 20-40% throughput gain.",
         "Highest-impact systems optimization. Reduces kernel launch overhead."),
        ("Liger Kernels", "kernel", -0.0, "not_started",
         "Fused Triton kernels for RMSNorm, RoPE, SwiGLU, cross-entropy. 15-25% speedup.",
         "Drop-in replacement. pip install liger-kernel."),
        ("QuaRot", "quantization", -0.01, "not_started",
         "Pre-GPTQ rotation transforms. Rotation matrices are seed-regenerable (free at inference).",
         "QuaRot/SpinQuant + GPTQ pipeline untested but promising."),
        ("Cautious Masking", "optimizer", -0.003, "not_started",
         "1 line of code on Muon. Masks updates where sign disagrees with momentum.",
         "Minimal overhead. Easy win."),
        ("Turbo-Muon", "optimizer", -0.01, "not_started",
         "Enhanced Muon variant used in frontier submissions.",
         "Used by mikeapedia in 1.1086 BPB submission."),
    ]
    count = 0
    for name, cat, delta, status, desc, notes in techniques:
        existing = get(name)
        if not existing:
            add(name, category=cat, expected_bpb_delta=delta,
                implementation_status=status, description=desc, interaction_notes=notes)
            count += 1
    return count
