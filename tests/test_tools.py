"""Unit tests for patchanvil.tools guardrails, tool methods, and rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchanvil.tools import (
    PathEscapeError,
    SyntaxValidationError,
    TestFileProtectedError,
    Toolbox,
)


def _make_sample_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()

    (repo / "src").mkdir()
    (repo / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    (repo / "src" / "helper.py").write_text(
        "VALUE = 1\nVALUE_TWO = 2\n",
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_calc.py").write_text(
        "from src.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (repo / "tests" / "helper.py").write_text("EXPECTED = 5\n", encoding="utf-8")
    (repo / "pkg" / "tests").mkdir(parents=True)
    (repo / "pkg" / "tests" / "util.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "test_top.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "top_test.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "conftest.py").write_text("", encoding="utf-8")

    # Symlink inside src/ pointing to a protected test file
    (repo / "src" / "sneaky_link.py").symlink_to(repo / "tests" / "test_calc.py")

    # Outside file and directory + symlinks escaping repo root
    secret = outside / "secret.txt"
    secret.write_text("TOP SECRET\n", encoding="utf-8")
    (outside / "nested.py").write_text("OUTSIDE = True\n", encoding="utf-8")
    (repo / "link_secret.txt").symlink_to(secret)
    (repo / "link_outside_dir").symlink_to(outside)

    return repo, outside


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside/secret.txt",
        "/etc/passwd",
        "link_secret.txt",
        "link_outside_dir",
        "link_outside_dir/nested.py",
    ],
)
def test_workspace_confinement_blocks_all_tools(tmp_path: Path, bad_path: str) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    box = Toolbox(repo)

    with pytest.raises(PathEscapeError):
        box.list_files(bad_path)
    with pytest.raises(PathEscapeError):
        box.search_code("SECRET", bad_path)
    with pytest.raises(PathEscapeError):
        box.read_file(bad_path)
    with pytest.raises(PathEscapeError):
        box.edit_file(bad_path, "a", "b")
    with pytest.raises(PathEscapeError):
        box.run_tests(bad_path)


@pytest.mark.parametrize(
    "protected_path",
    [
        "tests/test_calc.py",
        "tests/helper.py",
        "pkg/tests/util.py",
        "test_top.py",
        "top_test.py",
        "conftest.py",
        "src/sneaky_link.py",
    ],
)
def test_edit_file_blocks_protected_test_paths(tmp_path: Path, protected_path: str) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    target = (repo / protected_path).resolve()
    before = target.read_text(encoding="utf-8")
    box = Toolbox(repo)

    with pytest.raises(TestFileProtectedError):
        box.edit_file(protected_path, "assert", "pass #")

    assert target.read_text(encoding="utf-8") == before


def test_list_files_ignores_noise_and_respects_max_entries(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    for ignored in (".git", "__pycache__", ".venv"):
        d = repo / ignored
        d.mkdir()
        (d / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    box = Toolbox(repo)
    files = box.list_files()
    assert not any(
        part in {".git", "__pycache__", ".venv"} for f in files for part in Path(f).parts
    )
    assert "link_secret.txt" not in files
    assert "src/calc.py" in files

    limited = box.list_files(max_entries=2)
    assert len(limited) == 2


def test_search_code_literal_regex_and_skips_binary_and_ignored(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "noise.py").write_text("VALUE = 999\n", encoding="utf-8")
    (repo / "src" / "blob.bin").write_bytes(b"VALUE\x00BINARY\x00DATA")

    box = Toolbox(repo)
    literal = box.search_code("VALUE")
    assert all(m.path == "src/helper.py" for m in literal)
    assert len(literal) == 2

    regex_matches = box.search_code(r"def (add|mul)\(", regex=True)
    assert [m.line_number for m in regex_matches] == [1, 4]

    capped = box.search_code("VALUE", max_matches=1)
    assert len(capped) == 1


def test_read_file_slices_truncation_and_validation(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    box = Toolbox(repo)

    res = box.read_file("src/calc.py", start_line=1, end_line=3)
    assert res.path == "src/calc.py"
    assert res.start_line == 1
    assert res.end_line == 3
    assert res.total_lines == 5
    assert res.truncated is False
    assert res.content == "def add(a: int, b: int) -> int:\n    return a - b\n"

    trunc = box.read_file("src/calc.py", start_line=1, end_line=5, max_lines=2)
    assert trunc.end_line == 2
    assert trunc.truncated is True

    with pytest.raises(ValueError):
        box.read_file("src/calc.py", start_line=0)
    with pytest.raises(ValueError):
        box.read_file("src/calc.py", start_line=3, end_line=2)


def test_edit_file_exact_ambiguous_replace_all_and_syntax_rollback(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    box = Toolbox(repo)

    with pytest.raises(ValueError, match="not found"):
        box.edit_file("src/calc.py", "does_not_exist", "x")

    with pytest.raises(ValueError, match="Expected 1 occurrence"):
        box.edit_file("src/helper.py", "VALUE", "ITEM")

    multi = box.edit_file("src/helper.py", "VALUE", "ITEM", replace_all=True)
    assert multi.replacements == 2
    assert (repo / "src" / "helper.py").read_text(encoding="utf-8") == "ITEM = 1\nITEM_TWO = 2\n"

    # First valid edit on calc.py
    edit = box.edit_file("src/calc.py", "return a - b", "return a + b")
    assert edit.replacements == 1
    assert "-    return a - b" in edit.diff
    assert "+    return a + b" in edit.diff
    after_valid = (repo / "src" / "calc.py").read_text(encoding="utf-8")

    # Second edit introduces SyntaxError -> must roll back to after_valid, NOT original baseline
    with pytest.raises(SyntaxValidationError):
        box.edit_file("src/calc.py", "return a + b", "return (a + b")

    assert (repo / "src" / "calc.py").read_text(encoding="utf-8") == after_valid

    # Syntax error on first edit to a fresh file must leave no phantom snapshot entry
    fresh_box = Toolbox(repo)
    orig_calc = (repo / "src" / "calc.py").read_text(encoding="utf-8")
    with pytest.raises(SyntaxValidationError):
        fresh_box.edit_file("src/calc.py", "return a + b", "return (a + b")
    assert (repo / "src" / "calc.py").read_text(encoding="utf-8") == orig_calc
    assert fresh_box.rollback_all() == []


def test_snapshot_diff_and_rollback_all(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    calc_before = (repo / "src" / "calc.py").read_text(encoding="utf-8")
    helper_before = (repo / "src" / "helper.py").read_text(encoding="utf-8")

    box = Toolbox(repo)
    box.edit_file("src/calc.py", "return a - b", "return a + b")
    box.edit_file("src/helper.py", "VALUE = 1", "VALUE = 42")

    diff = box.get_diff()
    assert "a/src/calc.py" in diff
    assert "b/src/calc.py" in diff
    assert "a/src/helper.py" in diff
    assert "+VALUE = 42" in diff

    restored = box.rollback_all()
    assert len(restored) == 2
    assert (repo / "src" / "calc.py").read_text(encoding="utf-8") == calc_before
    assert (repo / "src" / "helper.py").read_text(encoding="utf-8") == helper_before
    assert box.get_diff() == ""
