"""Docs check: everything README.md points at exists (scripts, configs, files, make targets,
figure names), and every config it mentions validates."""

import re
from pathlib import Path

import pytest

from gg.analysis.presentation import FIGURES
from gg.config_check import check_config_file

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
# paths the README names as outputs or placeholders, created by the runs themselves
GENERATED = ("data/judge_calibration/",)


def _code(text: str) -> str:
    """Contents of fenced code blocks and inline code spans."""
    blocks = re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)
    spans = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.S))
    return "\n".join(blocks + spans)


def _paths(prefix_re: str) -> set[str]:
    found = re.findall(rf"\b((?:{prefix_re})/[A-Za-z0-9_./*-]*[A-Za-z0-9_*])", README)
    return {p for p in found if not p.startswith(GENERATED) and "<" not in p}


def test_readme_is_substantial():
    assert 150 <= len(README.splitlines()) <= 300
    for heading in (
        "Install",
        "Quickstart",
        "Repository layout",
        "Reproducing the experiments",
        "Hypotheses",
        "Where each method is implemented",
        "Outputs",
        "Reproducibility",
        "Configs",
        "Testing",
        "Scope and safety",
        "Terms",
    ):
        assert f"## {heading}" in README, heading


@pytest.mark.parametrize("path", sorted(_paths("scripts")))
def test_script_paths_exist(path):
    assert (ROOT / path).is_file(), path


@pytest.mark.parametrize("path", sorted(_paths("configs")))
def test_config_paths_exist_and_validate(path):
    assert (ROOT / path).is_file(), path
    check_config_file(ROOT / path)


@pytest.mark.parametrize("path", sorted(_paths("src|tests|ilab|data|prompts")))
def test_other_paths_exist(path):
    matches = list(ROOT.glob(path)) if "*" in path else [ROOT / path]
    assert matches and all(m.exists() for m in matches), path


def test_make_targets_exist():
    targets = set(re.findall(r"^([a-z][a-z-]*):", (ROOT / "Makefile").read_text(), flags=re.M))
    used = set(re.findall(r"\bmake ([a-z][a-z-]*)", _code(README)))
    assert used, "the README should show make commands"
    assert used <= targets, used - targets


def test_figure_names_exist():
    names = {f.name for f in FIGURES}
    section = README.split("## Hypotheses")[1].split("\n## ")[0]
    used = set(re.findall(r"`((?:v\d|h\d|gen|help|eq|judge)_[a-z0-9_]+)`", section))
    assert len(used) >= 12
    assert used <= names, used - names


def test_every_script_is_documented_somewhere():
    """Each entry point is either in the README or in ilab/README.md."""
    docs = README + (ROOT / "ilab" / "README.md").read_text(encoding="utf-8")
    for s in sorted((ROOT / "scripts").glob("*.py")) + [ROOT / "scripts" / "dry_run.sh"]:
        mentioned = f"scripts/{s.name}" in docs or s.stem in docs
        assert mentioned or s.name in {
            "build_helpfulness.py",
            "check_strategies.py",
            "run_sweep.py",
        }, s.name
