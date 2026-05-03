"""CLI interface: python -m experimentation_harness <command> [args]"""
from __future__ import annotations

import argparse
import json
import sys

from . import db, code_manager, experiment_registry, analysis, technique_registry
from .migrate_jsonl import migrate


def cmd_init(args):
    """Initialize the database and save current train_gpt.py as baseline."""
    from .config import TRAIN_SCRIPT, VARIANTS_DIR
    db.init_db()
    VARIANTS_DIR.mkdir(exist_ok=True)
    print("Database initialized.")

    # Save baseline variant
    if TRAIN_SCRIPT.exists():
        try:
            v = code_manager.save_variant("baseline", "Initial train_gpt.py snapshot")
            print(f"Saved baseline variant: {v.id} ({v.line_count} lines)")
        except ValueError:
            print("Baseline variant already exists.")

    # Seed techniques
    n = technique_registry.seed_techniques()
    if n:
        print(f"Seeded {n} techniques from research.")


def cmd_migrate_jsonl(args):
    """Import experiments from experiments.jsonl."""
    db.init_db()
    n = migrate()
    print(f"Imported {n} experiment(s).")


# --- Variant commands ---

def cmd_variant_save(args):
    """Save current train_gpt.py as a named variant."""
    parent = args.parent if hasattr(args, "parent") else None
    v = code_manager.save_variant(args.name, args.description or "", parent_name=parent)
    print(f"Saved variant '{v.name}' ({v.id}, {v.line_count} lines)")


def cmd_variant_list(args):
    """List all code variants."""
    variants = code_manager.list_variants()
    if not variants:
        print("No variants saved.")
        return
    print(f"{'Name':>20s}  {'ID':>8s}  {'Lines':>6s}  {'Created':>20s}  Description")
    print("-" * 80)
    for v in variants:
        created = v.created_at[:19] if v.created_at else ""
        print(f"{v.name:>20s}  {v.id:>8s}  {v.line_count:>6d}  {created:>20s}  {v.description[:30]}")


def cmd_variant_diff(args):
    """Show diff between two variants."""
    diff = code_manager.diff_variants(args.variant_a, args.variant_b)
    if diff:
        print(diff)
    else:
        print("No differences.")


def cmd_variant_apply(args):
    """Apply a variant to train_gpt.py."""
    diff = code_manager.apply_variant(args.name)
    if diff:
        print(f"Applied variant '{args.name}'. Changes:")
        # Show abbreviated diff
        lines = diff.splitlines()
        if len(lines) > 40:
            for line in lines[:20]:
                print(line)
            print(f"  ... ({len(lines) - 40} more lines) ...")
            for line in lines[-20:]:
                print(line)
        else:
            print(diff)
    else:
        print(f"Applied variant '{args.name}' (no changes from current).")


def cmd_variant_status(args):
    """Check current train_gpt.py against known variants."""
    status = code_manager.current_status()
    if status["matched_variant"]:
        print(f"Current train_gpt.py matches variant: {status['matched_variant']}")
    elif status["has_unsaved_changes"]:
        print("Current train_gpt.py has unsaved changes (doesn't match any variant).")
        print(f"SHA256: {status['current_sha256'][:16]}...")
    else:
        print("No train_gpt.py found.")


# --- Experiment commands ---

def cmd_exp_create(args):
    """Create a new planned experiment."""
    env_overrides = {}
    if args.env:
        for kv in args.env:
            if "=" in kv:
                k, v = kv.split("=", 1)
                env_overrides[k] = v

    tags = args.tags.split(",") if args.tags else None
    exp = experiment_registry.create(
        env_overrides=env_overrides,
        code_variant_name=args.variant,
        run_type=args.run_type,
        tags=tags,
        notes=args.notes or "",
        parent_id=args.parent,
        seed=args.seed,
    )
    print(f"Created experiment: {exp.id} (status={exp.status})")
    if env_overrides:
        print(f"  Overrides: {json.dumps(env_overrides)}")


def cmd_exp_list(args):
    """List experiments."""
    experiments = experiment_registry.list_experiments(
        status=args.status, tags=args.tags, sort_by=args.sort,
    )
    if not experiments:
        print("No experiments found.")
        return
    print(f"{'ID':>14s}  {'Status':>10s}  {'BPB':>8s}  {'Steps':>6s}  {'ms/step':>8s}  Tags")
    print("-" * 72)
    for exp in experiments:
        r = exp.results
        bpb = f"{r.val_bpb:.4f}" if r and r.val_bpb else "-"
        steps = str(r.steps) if r and r.steps else "-"
        ms = f"{r.ms_per_step:.1f}" if r and r.ms_per_step else "-"
        tags = exp.tags[:25] if exp.tags else ""
        print(f"{exp.id:>14s}  {exp.status:>10s}  {bpb:>8s}  {steps:>6s}  {ms:>8s}  {tags}")


def cmd_exp_compare(args):
    """Compare experiments side by side."""
    print(analysis.compare_experiments(args.ids))


def cmd_exp_best(args):
    """Show best experiments."""
    print(analysis.best_by_metric(metric=args.metric, n=args.n))


def cmd_exp_lineage(args):
    """Show experiment lineage."""
    chain = experiment_registry.lineage(args.id)
    if not chain:
        print(f"Experiment '{args.id}' not found.")
        return
    for i, exp in enumerate(chain):
        prefix = "  " * i + ("-> " if i > 0 else "")
        r = exp.results
        bpb = f"BPB={r.val_bpb:.4f}" if r and r.val_bpb else "no results"
        print(f"{prefix}{exp.id} ({exp.status}, {bpb})")


def cmd_exp_show(args):
    """Show full details of an experiment."""
    exp = experiment_registry.get(args.id)
    if not exp:
        print(f"Experiment '{args.id}' not found.")
        return
    print(f"ID:       {exp.id}")
    print(f"Status:   {exp.status}")
    print(f"Created:  {exp.created_at}")
    print(f"Run type: {exp.run_type}")
    print(f"Seed:     {exp.seed}")
    print(f"Tags:     {exp.tags}")
    print(f"Notes:    {exp.notes}")
    if exp.env_overrides:
        print(f"Overrides: {json.dumps(exp.env_overrides, indent=2)}")
    if exp.results:
        r = exp.results
        print(f"\nResults:")
        print(f"  val_bpb:    {r.val_bpb}")
        print(f"  val_loss:   {r.val_loss}")
        print(f"  steps:      {r.steps}")
        print(f"  ms/step:    {r.ms_per_step}")
        print(f"  artifact:   {r.artifact_mb} MB (quant model only, SI MB)")
        if r.submission_mb is not None:
            cap_mark = "OVER CAP" if r.submission_mb > 16.0 else "under cap"
            print(f"  submission: {r.submission_mb} MB (code + model, SI MB) [{cap_mark}, cap=16.0]")
        print(f"  peak mem:   {r.peak_mem_mb} MiB")


# --- Run commands ---

def cmd_run_launch(args):
    """Launch an experiment."""
    from . import run_orchestrator
    run_orchestrator.launch(
        args.id,
        probe=args.probe,
        pod_id=args.pod_id,
        ssh_host=args.ssh_host,
        ssh_port=args.ssh_port,
        dry_run=args.dry_run,
    )


def cmd_run_import(args):
    """Import results from a log file."""
    from . import run_orchestrator
    run_orchestrator.import_log(args.id, args.log_path)


# --- Technique commands ---

def cmd_technique_add(args):
    """Add a technique to the registry."""
    t = technique_registry.add(
        name=args.name,
        category=args.category or "",
        description=args.description or "",
        expected_bpb_delta=float(args.delta) if args.delta else None,
        implementation_status=args.status or "not_started",
    )
    print(f"Added technique: {t.name} ({t.id})")


def cmd_technique_list(args):
    """List techniques."""
    techniques = technique_registry.list_techniques(
        category=args.category, status=args.status,
    )
    if not techniques:
        print("No techniques registered.")
        return
    print(f"{'Name':>20s}  {'Category':>13s}  {'Status':>13s}  {'dBPB':>7s}  Description")
    print("-" * 85)
    for t in techniques:
        delta = f"{t.expected_bpb_delta:+.3f}" if t.expected_bpb_delta is not None else "-"
        print(f"{t.name:>20s}  {t.category:>13s}  {t.implementation_status:>13s}  {delta:>7s}  {t.description[:30]}")


def cmd_technique_impact(args):
    """Analyze technique impact."""
    print(analysis.technique_impact(args.name))


def cmd_sensitivity(args):
    """Analyze config parameter sensitivity."""
    print(analysis.config_sensitivity(args.param))


def main():
    parser = argparse.ArgumentParser(
        prog="experimentation_harness",
        description="Parameter Golf experimentation harness",
    )
    sub = parser.add_subparsers(dest="command")

    # init
    sub.add_parser("init", help="Initialize database and save baseline")

    # migrate-jsonl
    sub.add_parser("migrate-jsonl", help="Import experiments.jsonl")

    # variant
    variant_p = sub.add_parser("variant", help="Code variant management")
    variant_sub = variant_p.add_subparsers(dest="variant_cmd")

    vs = variant_sub.add_parser("save", help="Save current code as variant")
    vs.add_argument("name", help="Variant name")
    vs.add_argument("--description", "-d", help="Description")
    vs.add_argument("--parent", "-p", help="Parent variant name")

    variant_sub.add_parser("list", help="List variants")

    vd = variant_sub.add_parser("diff", help="Diff two variants")
    vd.add_argument("variant_a", help="First variant name")
    vd.add_argument("variant_b", help="Second variant name")

    va = variant_sub.add_parser("apply", help="Apply variant to train_gpt.py")
    va.add_argument("name", help="Variant name")

    variant_sub.add_parser("status", help="Check current file status")

    # exp
    exp_p = sub.add_parser("exp", help="Experiment management")
    exp_sub = exp_p.add_subparsers(dest="exp_cmd")

    ec = exp_sub.add_parser("create", help="Create planned experiment")
    ec.add_argument("--env", nargs="*", help="ENV_VAR=value overrides")
    ec.add_argument("--variant", "-v", help="Code variant name")
    ec.add_argument("--run-type", default="full", choices=["probe", "full"])
    ec.add_argument("--tags", "-t", help="Comma-separated tags")
    ec.add_argument("--notes", "-n", help="Notes")
    ec.add_argument("--parent", "-p", help="Parent experiment ID")
    ec.add_argument("--seed", type=int, default=1337)

    el = exp_sub.add_parser("list", help="List experiments")
    el.add_argument("--status", "-s", help="Filter by status")
    el.add_argument("--tags", "-t", help="Filter by tag")
    el.add_argument("--sort", default="created_at", help="Sort field")

    ecp = exp_sub.add_parser("compare", help="Compare experiments")
    ecp.add_argument("ids", nargs="+", help="Experiment IDs")

    eb = exp_sub.add_parser("best", help="Show best experiments")
    eb.add_argument("--metric", "-m", default="val_bpb")
    eb.add_argument("--n", type=int, default=10)

    eln = exp_sub.add_parser("lineage", help="Show experiment lineage")
    eln.add_argument("id", help="Experiment ID")

    es = exp_sub.add_parser("show", help="Show experiment details")
    es.add_argument("id", help="Experiment ID")

    # run
    run_p = sub.add_parser("run", help="Run management")
    run_sub = run_p.add_subparsers(dest="run_cmd")

    rl = run_sub.add_parser("launch", help="Launch experiment")
    rl.add_argument("id", help="Experiment ID")
    rl.add_argument("--probe", action="store_true", help="Quick probe run")
    rl.add_argument("--pod-id", help="Existing RunPod pod ID")
    rl.add_argument("--ssh-host", help="SSH host")
    rl.add_argument("--ssh-port", type=int, default=22)
    rl.add_argument("--dry-run", action="store_true")

    ri = run_sub.add_parser("import-log", help="Import results from log")
    ri.add_argument("id", help="Experiment ID")
    ri.add_argument("log_path", help="Path to log file")

    # technique
    tech_p = sub.add_parser("technique", help="Technique registry")
    tech_sub = tech_p.add_subparsers(dest="tech_cmd")

    ta = tech_sub.add_parser("add", help="Add technique")
    ta.add_argument("name", help="Technique name")
    ta.add_argument("--category", "-c")
    ta.add_argument("--description", "-d")
    ta.add_argument("--delta", help="Expected BPB delta")
    ta.add_argument("--status", "-s", default="not_started")

    tl = tech_sub.add_parser("list", help="List techniques")
    tl.add_argument("--category", "-c")
    tl.add_argument("--status", "-s")

    ti = tech_sub.add_parser("impact", help="Technique impact analysis")
    ti.add_argument("name", help="Technique name")

    # sensitivity
    sens = sub.add_parser("sensitivity", help="Config parameter sensitivity")
    sens.add_argument("param", help="Parameter name")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    dispatch = {
        "init": cmd_init,
        "migrate-jsonl": cmd_migrate_jsonl,
        "sensitivity": cmd_sensitivity,
    }

    # Top-level commands
    if args.command in dispatch:
        dispatch[args.command](args)
        return

    # Subcommand dispatch
    if args.command == "variant":
        cmds = {"save": cmd_variant_save, "list": cmd_variant_list,
                "diff": cmd_variant_diff, "apply": cmd_variant_apply,
                "status": cmd_variant_status}
        sub_cmd = getattr(args, "variant_cmd", None)
        if sub_cmd in cmds:
            cmds[sub_cmd](args)
        else:
            variant_p.print_help()

    elif args.command == "exp":
        cmds = {"create": cmd_exp_create, "list": cmd_exp_list,
                "compare": cmd_exp_compare, "best": cmd_exp_best,
                "lineage": cmd_exp_lineage, "show": cmd_exp_show}
        sub_cmd = getattr(args, "exp_cmd", None)
        if sub_cmd in cmds:
            cmds[sub_cmd](args)
        else:
            exp_p.print_help()

    elif args.command == "run":
        cmds = {"launch": cmd_run_launch, "import-log": cmd_run_import}
        sub_cmd = getattr(args, "run_cmd", None)
        if sub_cmd in cmds:
            cmds[sub_cmd](args)
        else:
            run_p.print_help()

    elif args.command == "technique":
        cmds = {"add": cmd_technique_add, "list": cmd_technique_list,
                "impact": cmd_technique_impact}
        sub_cmd = getattr(args, "tech_cmd", None)
        if sub_cmd in cmds:
            cmds[sub_cmd](args)
        else:
            tech_p.print_help()
