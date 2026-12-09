from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = (
    "README.md",
    "SPEC.md",
    "requirements.txt",
    "src/api.py",
    "src/grid",
    "src/eval",
    "src/algos",
    "src/exact",
    "src/stats",
    "src/viz",
    "src/ext",
    "src/runner",
    "experiments",
    "configs",
    "scripts",
    "tests",
    "results",
    "report",
    "docs",
)


def test_repo_layout():
    missing = [path for path in REQUIRED if not (ROOT / path).exists()]
    assert missing == []
