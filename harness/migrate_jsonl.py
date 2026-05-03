"""One-shot migration of experiments.jsonl into the SQLite database."""
from __future__ import annotations

import json

from .config import EXPERIMENTS_JSONL
from .db import transaction
from .models import RunResults


def migrate() -> int:
    """Import experiments from experiments.jsonl. Returns count of imported experiments."""
    if not EXPERIMENTS_JSONL.exists():
        print(f"No file found at {EXPERIMENTS_JSONL}")
        return 0

    count = 0
    with transaction() as conn:
        for line in EXPERIMENTS_JSONL.read_text().strip().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            exp_id = entry.get("id", f"imported_{count}")

            # Skip if already imported
            existing = conn.execute("SELECT id FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            if existing:
                print(f"  Skipping {exp_id} (already exists)")
                continue

            config = entry.get("config", {})
            results = entry.get("results", {})
            changes = entry.get("changes", [])
            tags = ",".join(changes) if changes else ""

            conn.execute(
                """INSERT INTO experiments
                   (id, status, created_at, config_json, env_overrides_json,
                    run_type, seed, notes, tags)
                   VALUES (?, 'completed', ?, ?, '{}', 'full', ?, ?, ?)""",
                (exp_id, entry.get("date", ""), json.dumps(config),
                 entry.get("seed", 1337), entry.get("notes", ""), tags),
            )

            if results:
                conn.execute(
                    """INSERT INTO experiment_results
                       (experiment_id, val_bpb, val_loss, steps, ms_per_step,
                        artifact_mb, peak_mem_mb)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (exp_id, results.get("val_bpb"), results.get("val_loss"),
                     results.get("steps"), results.get("ms_per_step"),
                     results.get("artifact_mb"), results.get("peak_mem_mb")),
                )

            count += 1
            print(f"  Imported {exp_id}")

    return count
