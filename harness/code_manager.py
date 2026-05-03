"""Manage named variants (snapshots) of train_gpt.py."""
from __future__ import annotations

import difflib
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Optional

from .config import TRAIN_SCRIPT, VARIANTS_DIR
from .db import transaction
from .models import CodeVariant


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_variant(
    name: str,
    description: str = "",
    code_text: Optional[str] = None,
    parent_name: Optional[str] = None,
) -> CodeVariant:
    """Save a named snapshot of train_gpt.py (or provided code) to the DB and variants/ dir."""
    if code_text is None:
        code_text = TRAIN_SCRIPT.read_text()

    line_count = len(code_text.splitlines())
    sha = _sha256(code_text)
    vid = str(uuid.uuid4())[:8]
    now = _now()

    parent_id = None
    diff_text = ""
    if parent_name:
        parent = get_variant(parent_name)
        if parent:
            parent_id = parent.id
            diff_text = _diff(parent.full_code, code_text, parent.name, name)

    with transaction() as conn:
        # Check for duplicate name
        existing = conn.execute("SELECT id FROM code_variants WHERE name = ?", (name,)).fetchone()
        if existing:
            raise ValueError(f"Variant '{name}' already exists. Use a different name.")

        conn.execute(
            """INSERT INTO code_variants
               (id, name, created_at, description, parent_variant_id, diff_from_parent,
                full_code, line_count, sha256)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (vid, name, now, description, parent_id, diff_text,
             code_text, line_count, sha),
        )

    # Also save to variants/ directory for easy file-level access
    VARIANTS_DIR.mkdir(exist_ok=True)
    (VARIANTS_DIR / f"{name}.py").write_text(code_text)

    return CodeVariant(
        id=vid, name=name, created_at=now, description=description,
        parent_variant_id=parent_id, diff_from_parent=diff_text,
        full_code=code_text, line_count=line_count, sha256=sha,
    )


def get_variant(name_or_id: str) -> Optional[CodeVariant]:
    """Retrieve a variant by name or ID."""
    with transaction() as conn:
        row = conn.execute(
            "SELECT * FROM code_variants WHERE name = ? OR id = ?",
            (name_or_id, name_or_id),
        ).fetchone()
        if not row:
            return None
        return CodeVariant(**dict(row))


def list_variants() -> list[CodeVariant]:
    """List all code variants, newest first."""
    with transaction() as conn:
        rows = conn.execute(
            "SELECT id, name, created_at, description, line_count, sha256 "
            "FROM code_variants ORDER BY created_at DESC"
        ).fetchall()
        return [
            CodeVariant(
                id=r["id"], name=r["name"], created_at=r["created_at"],
                description=r["description"], line_count=r["line_count"], sha256=r["sha256"],
            )
            for r in rows
        ]


def diff_variants(name_a: str, name_b: str) -> str:
    """Return unified diff between two named variants."""
    a = get_variant(name_a)
    b = get_variant(name_b)
    if not a:
        raise ValueError(f"Variant '{name_a}' not found")
    if not b:
        raise ValueError(f"Variant '{name_b}' not found")
    return _diff(a.full_code, b.full_code, a.name, b.name)


def apply_variant(name_or_id: str) -> str:
    """Write a variant's code to train_gpt.py. Returns the diff applied."""
    variant = get_variant(name_or_id)
    if not variant:
        raise ValueError(f"Variant '{name_or_id}' not found")

    current = TRAIN_SCRIPT.read_text() if TRAIN_SCRIPT.exists() else ""
    code = variant.full_code.decode() if isinstance(variant.full_code, bytes) else variant.full_code
    diff = _diff(current, code, "current", variant.name)
    TRAIN_SCRIPT.write_text(code)
    return diff


def current_status() -> dict:
    """Check current train_gpt.py against known variants.

    Returns dict with:
      - matched_variant: name if current file matches a known variant, else None
      - has_unsaved_changes: True if file differs from all known variants
      - current_sha256: hash of current file
    """
    if not TRAIN_SCRIPT.exists():
        return {"matched_variant": None, "has_unsaved_changes": False, "current_sha256": ""}

    current = TRAIN_SCRIPT.read_text()
    current_sha = _sha256(current)

    with transaction() as conn:
        row = conn.execute(
            "SELECT name FROM code_variants WHERE sha256 = ?", (current_sha,)
        ).fetchone()

    return {
        "matched_variant": row["name"] if row else None,
        "has_unsaved_changes": row is None,
        "current_sha256": current_sha,
    }


def _diff(text_a: str | bytes, text_b: str | bytes, label_a: str, label_b: str) -> str:
    if isinstance(text_a, bytes):
        text_a = text_a.decode()
    if isinstance(text_b, bytes):
        text_b = text_b.decode()
    lines_a = text_a.splitlines(keepends=True)
    lines_b = text_b.splitlines(keepends=True)
    return "".join(difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b))
