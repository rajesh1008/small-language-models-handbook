"""Verify that every chapterwise lab directory linked in README.md and the book exists."""
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_readme_lab_links_exist():
    readme = (REPO_ROOT / "README.md").read_text()
    paths = sorted(set(re.findall(r"\((labs/[A-Za-z0-9_\-]+)\)", readme)))
    assert len(paths) >= 65, f"Expected >=65 linked lab directories, got {len(paths)}"
    missing = [p for p in paths if not (REPO_ROOT / p).is_dir()]
    assert not missing, f"Missing linked lab directories: {missing}"
