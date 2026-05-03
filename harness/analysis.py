"""Analysis tools: compare experiments, technique impact, suggestions."""
from __future__ import annotations

from typing import Optional

from .db import transaction
from . import experiment_registry


def compare_experiments(exp_ids: list[str]) -> str:
    """Side-by-side comparison of experiments. Returns formatted table."""
    experiments = [experiment_registry.get(eid) for eid in exp_ids]
    experiments = [e for e in experiments if e]
    if not experiments:
        return "No experiments found."

    # Collect all config keys across experiments
    all_keys = set()
    for exp in experiments:
        all_keys.update(exp.config.keys())

    # Find keys that differ
    diff_keys = set()
    for key in all_keys:
        vals = [exp.config.get(key) for exp in experiments]
        if len(set(str(v) for v in vals)) > 1:
            diff_keys.add(key)

    lines = []
    # Header
    header = f"{'':>25s}"
    for exp in experiments:
        header += f"  {exp.id:>14s}"
    lines.append(header)
    lines.append("-" * len(header))

    # Results
    lines.append(f"{'status':>25s}" + "".join(f"  {e.status:>14s}" for e in experiments))
    if any(e.results for e in experiments):
        for metric in ("val_bpb", "val_loss", "steps", "ms_per_step", "artifact_mb", "submission_mb", "peak_mem_mb"):
            row = f"{metric:>25s}"
            for exp in experiments:
                val = getattr(exp.results, metric, None) if exp.results else None
                row += f"  {val if val is not None else '-':>14}"
            lines.append(row)

    # Differing config keys
    if diff_keys:
        lines.append("")
        lines.append("Config differences:")
        for key in sorted(diff_keys):
            row = f"{key:>25s}"
            for exp in experiments:
                val = exp.config.get(key, "-")
                row += f"  {str(val):>14s}"
            lines.append(row)

    # Tags
    lines.append("")
    lines.append(f"{'tags':>25s}" + "".join(f"  {e.tags[:14]:>14s}" for e in experiments))

    return "\n".join(lines)


def technique_impact(technique_name: str) -> str:
    """Analyze average BPB when a technique is present vs absent."""
    with transaction() as conn:
        # Experiments WITH this technique
        with_rows = conn.execute(
            """SELECT AVG(r.val_bpb) as avg_bpb, COUNT(*) as n
               FROM experiment_techniques et
               JOIN experiments e ON et.experiment_id = e.id
               JOIN experiment_results r ON e.id = r.experiment_id
               JOIN techniques t ON et.technique_id = t.id
               WHERE t.name = ? AND r.val_bpb IS NOT NULL""",
            (technique_name,),
        ).fetchone()

        # Experiments WITHOUT this technique
        without_rows = conn.execute(
            """SELECT AVG(r.val_bpb) as avg_bpb, COUNT(*) as n
               FROM experiments e
               JOIN experiment_results r ON e.id = r.experiment_id
               WHERE e.id NOT IN (
                   SELECT et.experiment_id FROM experiment_techniques et
                   JOIN techniques t ON et.technique_id = t.id
                   WHERE t.name = ?
               ) AND r.val_bpb IS NOT NULL""",
            (technique_name,),
        ).fetchone()

    lines = [f"Technique: {technique_name}"]
    if with_rows and with_rows["n"] > 0:
        lines.append(f"  With:    avg BPB = {with_rows['avg_bpb']:.4f} (n={with_rows['n']})")
    else:
        lines.append("  With:    no completed experiments")
    if without_rows and without_rows["n"] > 0:
        lines.append(f"  Without: avg BPB = {without_rows['avg_bpb']:.4f} (n={without_rows['n']})")
    else:
        lines.append("  Without: no completed experiments")

    if (with_rows and with_rows["n"] > 0 and without_rows and without_rows["n"] > 0):
        delta = with_rows["avg_bpb"] - without_rows["avg_bpb"]
        lines.append(f"  Delta:   {delta:+.4f} BPB ({'better' if delta < 0 else 'worse'})")

    return "\n".join(lines)


def best_by_metric(metric: str = "val_bpb", n: int = 10) -> str:
    """Format a leaderboard of top N experiments."""
    experiments = experiment_registry.best(n=n, metric=metric)
    if not experiments:
        return "No completed experiments."

    lines = [f"{'Rank':>4s}  {'ID':>14s}  {'BPB':>8s}  {'Loss':>8s}  {'Steps':>6s}  {'ms/step':>8s}  {'model':>6s}  {'submit':>7s}  Tags"]
    lines.append("-" * 100)
    for i, exp in enumerate(experiments, 1):
        r = exp.results
        if not r:
            continue
        bpb = f"{r.val_bpb:.4f}" if r.val_bpb else "-"
        loss = f"{r.val_loss:.4f}" if r.val_loss else "-"
        steps = str(r.steps) if r.steps else "-"
        ms = f"{r.ms_per_step:.1f}" if r.ms_per_step else "-"
        mb = f"{r.artifact_mb:.2f}" if r.artifact_mb else "-"
        sub = f"{r.submission_mb:.3f}" if r.submission_mb else "-"
        if r.submission_mb and r.submission_mb > 16.0:
            sub = f"{sub}!"  # over-cap flag
        tags = exp.tags[:30] if exp.tags else ""
        lines.append(f"{i:>4d}  {exp.id:>14s}  {bpb:>8s}  {loss:>8s}  {steps:>6s}  {ms:>8s}  {mb:>6s}  {sub:>7s}  {tags}")

    return "\n".join(lines)


def config_sensitivity(param_name: str) -> str:
    """Show how varying a parameter affects BPB across experiments."""
    with transaction() as conn:
        rows = conn.execute(
            """SELECT e.id, e.config_json, r.val_bpb
               FROM experiments e
               JOIN experiment_results r ON e.id = r.experiment_id
               WHERE r.val_bpb IS NOT NULL
               ORDER BY r.val_bpb ASC""",
        ).fetchall()

    if not rows:
        return "No completed experiments."

    import json
    entries = []
    for row in rows:
        config = json.loads(row["config_json"])
        val = config.get(param_name) or config.get(param_name.upper()) or config.get(param_name.lower())
        if val is not None:
            entries.append((row["id"], val, row["val_bpb"]))

    if not entries:
        return f"Parameter '{param_name}' not found in any experiment configs."

    lines = [f"{'ID':>14s}  {param_name:>15s}  {'BPB':>8s}"]
    lines.append("-" * 42)
    for eid, val, bpb in entries:
        lines.append(f"{eid:>14s}  {str(val):>15s}  {bpb:.4f}")

    return "\n".join(lines)
