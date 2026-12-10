"""Run one or more behavior evaluations from one shared YAML config."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def run(command: list[str]) -> None:
    print("\n+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def validate_named(entries: object, kind: str, required: set[str]) -> list[str]:
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"config {kind} must be a nonempty list")
    names = []
    for entry in entries:
        if not isinstance(entry, dict) or not required <= entry.keys():
            raise SystemExit(f"each of {kind} needs {', '.join(sorted(required))}")
        name = entry["name"]
        if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
            raise SystemExit(f"unsafe {kind} name {name!r}")
        names.append(name)
    if len(names) != len(set(names)):
        raise SystemExit(f"{kind} names must be unique")
    return names


def expand_checkpoints(entries: list[dict]) -> list[dict]:
    """One arm per revision: NAME with `revisions: [a, b]` becomes NAME_a, NAME_b."""
    expanded = []
    for entry in entries:
        if "revisions" not in entry:
            expanded.append(entry)
            continue
        revisions = entry["revisions"]
        if "revision" in entry:
            raise SystemExit(f"checkpoint {entry['name']}: use revision or revisions, "
                             "not both")
        if (not isinstance(revisions, list) or not revisions or
                not all(isinstance(revision, str) for revision in revisions)):
            raise SystemExit(f"checkpoint {entry['name']}: revisions must be a "
                             "nonempty list of branch names")
        shared = {key: value for key, value in entry.items() if key != "revisions"}
        expanded += [{**shared, "name": f"{entry['name']}_{revision}",
                      "revision": revision} for revision in revisions]
    return expanded


def validate(config: dict) -> None:
    if "judge" in config:
        raise SystemExit("`judge:` is now a `judges:` list of named judges; "
                         "see configs/evaluation.yaml")
    if "reference_checkpoint" in config:
        raise SystemExit("`reference_checkpoint` is no longer used; delete it from the config")
    required = {"behaviors", "output_root", "checkpoints", "judges", "seed"}
    missing = required - config.keys()
    if missing:
        raise SystemExit(f"config missing: {', '.join(sorted(missing))}")
    behaviors = config["behaviors"]
    if (not isinstance(behaviors, list) or not behaviors or
            not all(isinstance(path, str) for path in behaviors)):
        raise SystemExit("behaviors must be a nonempty list of paths")
    if len(behaviors) != len(set(behaviors)):
        raise SystemExit("behavior paths must be unique")

    validate_named(config["checkpoints"], "checkpoints", {"name", "model"})
    # Expanded names must also be safe and unique, e.g. against a hand-written
    # base_stage2-step47684 next to a revisions list that makes the same arm.
    validate_named(expand_checkpoints(config["checkpoints"]), "checkpoints",
                   {"name", "model"})
    if not isinstance(config["seed"], int):
        raise SystemExit("seed must be an integer")

    validate_named(config["judges"], "judges", {"name", "backend", "model"})
    for judge in config["judges"]:
        if judge["backend"] not in {"local", "openrouter"}:
            raise SystemExit("judge backend must be local or openrouter")
        if "reasoning_effort" in judge and judge["backend"] != "openrouter":
            raise SystemExit("judge reasoning_effort needs backend: openrouter")
        if judge.get("input", "raw") not in {"raw", "visible"}:
            raise SystemExit("judge input must be raw or visible")
        if judge.get("assistant_input", "raw") not in {"raw", "visible"}:
            raise SystemExit("judge assistant_input must be raw or visible")
        if "assistant_input" in judge and not judge.get("split"):
            raise SystemExit("judge assistant_input needs split: true")
        if "behavior_from" in judge and not judge.get("split"):
            raise SystemExit("judge behavior_from needs split: true")


def add_option(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def select(available: list[str], selected: list[str], flag: str) -> list[str]:
    """The names passed with --FLAG, in config order; all of them if none."""
    if not selected:
        return available
    if len(selected) != len(set(selected)):
        raise SystemExit(f"--{flag} selections must be unique")
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise SystemExit(f"unknown {flag}(s): {', '.join(unknown)}; "
                         f"configured: {', '.join(available)}")
    return [name for name in available if name in selected]


def resolve_behavior_paths(config: dict, selected: list[str]) -> list[Path]:
    paths = [Path(path) if Path(path).is_absolute() else ROOT / path
             for path in config["behaviors"]]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit("missing behavior files: " + ", ".join(map(str, missing)))
    by_name = {path.stem: path for path in paths}
    return [by_name[name] for name in select(list(by_name), selected, "behavior")]


def evaluate(config: dict, behavior: Path, checkpoints: list[dict],
             judges: list[dict], limit: int | None, generate: bool) -> None:
    python = sys.executable
    output_root = Path(config["output_root"])
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    suffix = config.get("run_suffix", "")
    output_dir = output_root / (behavior.stem + (f"_{suffix}" if suffix else ""))
    generation = config.get("generation", {})

    print(f"\n{'=' * 72}\nbehavior: {behavior.stem}\n{'=' * 72}", flush=True)
    generated = []
    for checkpoint in checkpoints:
        output = output_dir / checkpoint["name"] / "generations.jsonl"
        generated.append(output)
        if not generate:
            if not output.exists():
                raise SystemExit(f"--no-generate: missing {output}")
            continue
        command = [python, "src/generate.py",
                   "--name", checkpoint["name"],
                   # A local folder may start with ~ (Hub IDs never do).
                   "--model", os.path.expanduser(checkpoint["model"]),
                   "--behavior", str(behavior),
                   "--out", str(output),
                   "--seed", str(config["seed"])]
        for flag, key in (
            ("--revision", "revision"),
            ("--tokenizer", "tokenizer"),
            ("--tokenizer-revision", "tokenizer_revision"),
            ("--prefill", "prefill"),
        ):
            add_option(command, flag, checkpoint.get(key))
        if checkpoint.get("no_system"):
            command.append("--no-system")
        for flag, key in (
            ("--temperature", "temperature"),
            ("--top-p", "top_p"),
            ("--max-tokens", "max_tokens"),
            ("--max-model-len", "max_model_len"),
            ("--batch-size", "batch_size"),
            ("--n-samples", "n_samples"),
            ("--gpu-budget-gib", "gpu_budget_gib"),
            ("--gpu-headroom-gib", "gpu_headroom_gib"),
        ):
            add_option(command, flag, generation.get(key))
        add_option(command, "--limit", limit)
        run(command)

    for judge in judges:
        command = [python, "src/judge.py", *map(str, generated),
                   "--name", judge["name"],
                   "--backend", judge["backend"], "--model", judge["model"]]
        add_option(command, "--reasoning-effort", judge.get("reasoning_effort"))
        add_option(command, "--input-mode", judge.get("input", "raw"))
        add_option(command, "--assistant", judge.get("assistant"))
        if judge.get("split"):
            command.append("--split")
        add_option(command, "--assistant-input", judge.get("assistant_input"))
        add_option(command, "--behavior-from", judge.get("behavior_from"))
        add_option(command, "--batch-size", judge.get("batch_size"))
        add_option(command, "--max-tokens", judge.get("max_tokens"))
        add_option(command, "--max-model-len", judge.get("max_model_len"))
        add_option(command, "--gpu-budget-gib", judge.get("gpu_budget_gib"))
        add_option(command, "--gpu-headroom-gib", judge.get("gpu_headroom_gib"))
        add_option(command, "--limit", limit)
        run(command)

    command = [python, "src/report.py", str(output_dir)]
    for checkpoint in config["checkpoints"]:
        command += ["--checkpoint", checkpoint["name"]]
    for judge in config["judges"]:
        command += ["--judge", judge["name"]]
    # The report reads every arm, including ones another job is still writing;
    # a failed report is redone by the next run, so it doesn't stop this one.
    try:
        run(command)
    except subprocess.CalledProcessError as error:
        print(f"report for {output_dir} failed (exit {error.returncode}); "
              "rerun src/report.py once the other jobs finish", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--behavior", action="append", default=[],
        help="configured behavior to run; repeat for several; default: all")
    parser.add_argument(
        "--checkpoint", action="append", default=[],
        help="configured checkpoint to generate and judge; repeat for several; "
             "default: all")
    parser.add_argument(
        "--judge", action="append", default=[],
        help="configured judge to run; repeat for several; default: all")
    parser.add_argument("--limit", type=int, help="first N questions per behavior")
    parser.add_argument(
        "--no-generate", action="store_true",
        help="only judge existing generations; stops if one is missing")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")

    config = yaml.safe_load(args.config.resolve().read_text())
    if not isinstance(config, dict):
        raise SystemExit("config must be a YAML mapping")
    validate(config)
    config["checkpoints"] = expand_checkpoints(config["checkpoints"])
    checkpoints = {entry["name"]: entry for entry in config["checkpoints"]}
    judges = {entry["name"]: entry for entry in config["judges"]}
    checkpoints = [checkpoints[name] for name in
                   select(list(checkpoints), args.checkpoint, "checkpoint")]
    judges = [judges[name] for name in select(list(judges), args.judge, "judge")]
    if "OPENROUTER_API_KEY" not in os.environ:
        api = [judge["name"] for judge in judges if judge["backend"] == "openrouter"]
        if api and args.judge:
            raise SystemExit(f"--judge {api[0]} needs OPENROUTER_API_KEY set")
        if api:
            print(f"skipping {', '.join(api)}: OPENROUTER_API_KEY is not set",
                  flush=True)
            judges = [judge for judge in judges if judge["backend"] != "openrouter"]

    # Logged so each run records which card it used; unset means every card is visible.
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}",
          flush=True)
    for behavior in resolve_behavior_paths(config, args.behavior):
        evaluate(config, behavior, checkpoints, judges, args.limit,
                 not args.no_generate)


if __name__ == "__main__":
    main()
