#!/usr/bin/env python3
"""Run lightweight repository checks without loading model weights or CUDA."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    from tools.event_config import load_event_config
except ModuleNotFoundError:  # direct execution
    from event_config import load_event_config


REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    ".gitignore",
    "pyproject.toml",
    "environment.yaml",
    "src/__init__.py",
    "tools/run_event_pipeline.py",
)

FORBIDDEN_SUFFIXES = {
    ".mcap",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
}

SECRET_PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "GitHub fine-grained token": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
}

ABSOLUTE_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(/home/[A-Za-z0-9_.-]+/|/data/conda_envs/|C:\\Users\\)"
)

SAMPLE_DEFAULT_PATTERN = re.compile(
    r"default\s*=\s*[\"'](?:001085|000990)[\"']|"
    r"DEFAULT_FRAMES\s*=|"
    r"[\"']object_name[\"']\s*:\s*[\"']mouse[\"']"
)


def iter_text_files(root: Path):
    suffixes = {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".txt"}
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() in suffixes:
            yield path


def check_required(root: Path) -> list[str]:
    return [f"missing required file: {name}" for name in REQUIRED_FILES if not (root / name).is_file()]


def check_syntax(root: Path) -> list[str]:
    errors: list[str] = []
    for folder in (root / "src", root / "tools", root / "tests"):
        if not folder.exists():
            continue
        for path in folder.rglob("*.py"):
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            except (SyntaxError, UnicodeDecodeError) as exc:
                errors.append(f"syntax error: {path.relative_to(root)}: {exc}")
    return errors


def check_private_paths(root: Path) -> list[str]:
    findings: list[str] = []
    for path in iter_text_files(root):
        if path.resolve() == Path(__file__).resolve():
            continue
        # Documentation intentionally uses generic placeholders such as /path/to.
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if ABSOLUTE_PATH_PATTERN.search(line):
                findings.append(f"private absolute path: {path.relative_to(root)}:{number}")
    return findings


def check_secrets(root: Path) -> list[str]:
    findings: list[str] = []
    for path in iter_text_files(root):
        text = path.read_text(encoding="utf-8")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append(f"possible {label}: {path.relative_to(root)}")
    return findings


def check_sample_defaults(root: Path) -> list[str]:
    findings: list[str] = []
    for path in (root / "src", root / "tools"):
        if not path.exists():
            continue
        for file in path.rglob("*.py"):
            for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                if SAMPLE_DEFAULT_PATTERN.search(line):
                    findings.append(
                        f"sample-specific default: {file.relative_to(root)}:{number}: {line.strip()}"
                    )
    return findings


def check_large_or_forbidden_files(root: Path, limit_mib: int) -> list[str]:
    findings: list[str] = []
    limit = limit_mib * 1024 * 1024
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(root)
        if path.stat().st_size > limit:
            findings.append(
                f"large file > {limit_mib} MiB: {relative} ({path.stat().st_size} bytes)"
            )
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(f"model/raw file in repository: {relative}")
        if path.suffix.lower() == ".pkl" and "tests" not in relative.parts:
            findings.append(f"dataset pickle in repository: {relative}")
    return findings


def check_event_examples(root: Path) -> list[str]:
    findings: list[str] = []
    for path in sorted((root / "configs" / "events").glob("*.yaml")):
        try:
            load_event_config(path, repo_root=root)
        except Exception as exc:  # report all configuration errors together
            findings.append(f"invalid event config {path.relative_to(root)}: {exc}")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--large-file-mib", type=int, default=50)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()

    checks = (
        ("required files", check_required(root)),
        ("Python syntax", check_syntax(root)),
        ("private paths", check_private_paths(root)),
        ("secrets", check_secrets(root)),
        ("sample defaults", check_sample_defaults(root)),
        ("large/forbidden files", check_large_or_forbidden_files(root, args.large_file_mib)),
        ("event configs", check_event_examples(root)),
    )

    errors: list[str] = []
    for label, findings in checks:
        if findings:
            print(f"FAIL  {label}")
            for finding in findings:
                print(f"  - {finding}")
            errors.extend(findings)
        else:
            print(f"PASS  {label}")

    if errors:
        print(f"\n{len(errors)} issue(s) found")
        return 1
    print("\nproject checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
