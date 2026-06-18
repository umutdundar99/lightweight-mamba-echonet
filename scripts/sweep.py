from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _as_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def build_commands(spec: dict) -> list[list[str]]:
    script = spec.get("script", "scripts/train.py")
    base = [f"{k}={v}" for k, v in spec.get("base_overrides", {}).items()] if isinstance(
        spec.get("base_overrides"), dict
    ) else list(spec.get("base_overrides", []))

    commands: list[list[str]] = []
    if "grid" in spec:
        multirun = [f"{key}={','.join(_as_list(values))}" for key, values in spec["grid"].items()]
        commands.append([sys.executable, script, "-m", *base, *multirun])
    for run in spec.get("runs", []):
        overrides = [f"{key}={value}" for key, value in run.items()]
        commands.append([sys.executable, script, *base, *overrides])
    if not commands:
        raise ValueError("sweep spec must define 'grid' and/or 'runs'")
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or launch Hydra sweep commands")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    spec = yaml.safe_load(args.spec.read_text())
    commands = build_commands(spec)

    for command in commands:
        print(" ".join(command))
    if args.launch:
        for command in commands:
            subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
