"""Unit tests for patchanvil.tools guardrails, tool methods, and rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchanvil.tools import (
    PathEscapeError,
    SensitivePathError,
    SyntaxValidationError,
    TestFileProtectedError,
    Toolbox,
    is_protected_test_path,
    is_sensitive_path,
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


@pytest.mark.parametrize(
    "secret_path",
    [
        ".env",
        ".env.local",
        "sub/.ENV.PROD",
        "cert.pem",
        "private.key",
        "id_rsa",
        "id_rsa_prod",
        "id_ed25519_sk",
        "id_ed25519.pub",
        ".netrc",
        ".npmrc",
        ".git/config",
        ".patchanvil/traces/run.json",
        "innocent_env_link.txt",
    ],
)
def test_sensitive_paths_blocked_across_all_tools(tmp_path: Path, secret_path: str) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / ".ENV.PROD").write_text("SECRET=3\n", encoding="utf-8")
    (repo / "cert.pem").write_text("KEY\n", encoding="utf-8")
    (repo / "private.key").write_text("KEY\n", encoding="utf-8")
    (repo / "id_rsa").write_text("KEY\n", encoding="utf-8")
    (repo / "id_rsa_prod").write_text("KEY\n", encoding="utf-8")
    (repo / "id_ed25519_sk").write_text("KEY\n", encoding="utf-8")
    (repo / "id_ed25519.pub").write_text("PUB\n", encoding="utf-8")
    (repo / ".netrc").write_text("machine x\n", encoding="utf-8")
    (repo / ".npmrc").write_text("//auth\n", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / ".patchanvil" / "traces").mkdir(parents=True)
    (repo / ".patchanvil" / "traces" / "run.json").write_text("{}\n", encoding="utf-8")
    (repo / "innocent_env_link.txt").symlink_to(repo / ".env")

    box = Toolbox(repo)
    assert is_sensitive_path(repo, secret_path) is True
    with pytest.raises(SensitivePathError):
        box.list_files(secret_path)
    with pytest.raises(SensitivePathError):
        box.search_code("SECRET", secret_path)
    with pytest.raises(SensitivePathError):
        box.read_file(secret_path)
    with pytest.raises(SensitivePathError):
        box.edit_file(secret_path, "a", "b")
    with pytest.raises(SensitivePathError):
        box.run_tests(secret_path)


def test_env_templates_allowed_and_list_search_skip_sensitive_silently(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    (repo / ".env").write_text("SECRET=topsecret\n", encoding="utf-8")
    (repo / ".env.example").write_text("API_KEY=changeme\n", encoding="utf-8")
    (repo / ".env.sample").write_text("TOKEN=example\n", encoding="utf-8")
    (repo / ".env.template").write_text("URL=http://localhost\n", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("topsecret\n", encoding="utf-8")
    (repo / "sneaky_env.txt").symlink_to(repo / ".env")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "pkg.py").write_text("topsecret\n", encoding="utf-8")

    box = Toolbox(repo)
    files = box.list_files(".")
    assert ".env" not in files
    assert "sneaky_env.txt" not in files
    assert ".git/config" not in files
    assert ".env.example" in files
    assert ".env.sample" in files
    assert ".env.template" in files
    assert box.read_file(".env.example").content == "API_KEY=changeme"
    assert box.search_code("topsecret", ".") == []

    with pytest.raises(PathEscapeError):
        box.list_files(".venv")
    with pytest.raises(PathEscapeError):
        box.read_file(".venv/pkg.py")


@pytest.mark.parametrize(
    "path",
    [
        "test/helper.py",
        "testing/fixtures.py",
        "test.py",
        "tests.py",
        "math_tests.py",
        "pyproject.toml",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "setup.cfg",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
        "evil.pth",
    ],
)
def test_edit_file_blocks_expanded_tests_and_config_files(tmp_path: Path, path: str) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x = 1\n", encoding="utf-8")
    box = Toolbox(repo)

    if path in {"test/helper.py", "testing/fixtures.py", "test.py", "tests.py", "math_tests.py"}:
        assert is_protected_test_path(repo, path) is True

    with pytest.raises(TestFileProtectedError):
        box.edit_file(path, "x = 1", "x = 2")
    assert target.read_text(encoding="utf-8") == "x = 1\n"


def test_edit_file_blocks_hardlink_to_protected_or_sensitive_file(tmp_path: Path) -> None:
    import os

    repo, _ = _make_sample_repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    os.link(repo / "tests" / "test_calc.py", repo / "src" / "hard_test.py")
    os.link(repo / "pyproject.toml", repo / "src" / "hard_cfg.toml")
    os.link(repo / ".env", repo / "src" / "hard_env.txt")

    box = Toolbox(repo)
    with pytest.raises(TestFileProtectedError):
        box.edit_file("src/hard_test.py", "assert", "pass #")
    with pytest.raises(TestFileProtectedError):
        box.edit_file("src/hard_cfg.toml", "x", "y")
    with pytest.raises(SensitivePathError):
        box.edit_file("src/hard_env.txt", "1", "2")


def test_edit_file_compile_catches_semantic_error_and_accepts_utf8_bom(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    mod = repo / "src" / "mod.py"
    mod.write_text("def ok():\n    x = 1\n", encoding="utf-8")
    bom_mod = repo / "src" / "bom_mod.py"
    bom_mod.write_bytes(b"\xef\xbb\xbfVALUE = 1\n")

    box = Toolbox(repo)
    # Semantic SyntaxError: top-level return (compile() catches what ast.parse misses)
    with pytest.raises(SyntaxValidationError, match="return"):
        box.edit_file("src/mod.py", "def ok():\n    x = 1", "return 1\n")
    assert mod.read_text(encoding="utf-8") == "def ok():\n    x = 1\n"
    assert box.snapshots.is_tracked(mod) is False

    # Null byte produces ValueError -> SyntaxValidationError without mutating disk
    with pytest.raises(SyntaxValidationError):
        box.edit_file("src/mod.py", "x = 1", "x = '\x00'")
    assert mod.read_text(encoding="utf-8") == "def ok():\n    x = 1\n"
    assert box.snapshots.is_tracked(mod) is False

    # UTF-8 BOM Python file edits cleanly with compile(bytes, ...)
    res = box.edit_file("src/bom_mod.py", "VALUE = 1", "VALUE = 2")
    assert res.replacements == 1
    assert bom_mod.read_bytes() == b"\xef\xbb\xbfVALUE = 2\n"


def test_edit_file_crlf_line_splitting_binary_and_trailing_newline_diff(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    crlf = repo / "src" / "win.py"
    crlf.write_bytes(b"def f():\r\n    return 1\r\n")
    sep_file = repo / "src" / "sep.txt"
    sep_file.write_text("line1\u2028same\nline2\n", encoding="utf-8")
    bin_file = repo / "src" / "data.bin"
    bin_file.write_bytes(b"abc\x00def")
    bad_utf8 = repo / "src" / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfehello")
    no_nl = repo / "src" / "nonl.txt"
    no_nl.write_text("alpha", encoding="utf-8")

    box = Toolbox(repo)
    box.edit_file("src/win.py", "def f():\n    return 1", "def f():\n    return 2")
    assert crlf.read_bytes() == b"def f():\r\n    return 2\r\n"

    read_sep = box.read_file("src/sep.txt")
    assert read_sep.total_lines == 2
    hits = box.search_code("line2", "src/sep.txt")
    assert [h.line_number for h in hits] == [2]

    with pytest.raises(ValueError, match="binary"):
        box.read_file("src/data.bin")
    with pytest.raises(ValueError, match="binary"):
        box.edit_file("src/data.bin", "abc", "xyz")
    with pytest.raises(ValueError, match="UTF-8"):
        box.edit_file("src/bad.txt", "hello", "world")

    diff_res = box.edit_file("src/nonl.txt", "alpha", "beta")
    assert "\\ No newline at end of file" in diff_res.diff


def test_snapshots_symlink_swap_and_partial_restore_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    calc = repo / "src" / "calc.py"
    helper = repo / "src" / "helper.py"
    orig_calc = calc.read_bytes()
    orig_helper = helper.read_bytes()

    box = Toolbox(repo)
    box.edit_file("src/calc.py", "return a - b", "return a + b")
    box.edit_file("src/helper.py", "VALUE = 1", "VALUE = 99")

    calc.unlink()
    calc.symlink_to(repo / "tests" / "test_calc.py")
    with pytest.raises(PathEscapeError, match="symlink"):
        box.get_diff()

    # Simulate OSError on calc.py write_bytes while helper.py still restores
    real_write_bytes = Path.write_bytes
    failed_once = False

    def flaky_write_bytes(self: Path, data: bytes) -> int:
        nonlocal failed_once
        if self == calc.resolve() and not failed_once:
            failed_once = True
            raise OSError("disk full")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky_write_bytes)
    with pytest.raises(OSError, match="Failed to restore 1 file"):
        box.rollback_all()
    assert helper.read_bytes() == orig_helper
    assert not calc.is_symlink()

    monkeypatch.setattr(Path, "write_bytes", real_write_bytes)
    box.rollback_all()
    assert calc.read_bytes() == orig_calc


def test_normalize_test_target_and_timeout_clamping(tmp_path: Path) -> None:
    repo, _ = _make_sample_repo(tmp_path)
    box = Toolbox(repo, timeout_seconds=5.0)
    assert box.normalize_test_target("./tests/test_calc.py::test_add") == (
        "tests/test_calc.py::test_add"
    )
    with pytest.raises(PathEscapeError):
        box.normalize_test_target("tests/test_calc.py::test_add\x00")
    with pytest.raises(ValueError, match="timeout_seconds"):
        box.run_tests(timeout_seconds=float("nan"))
    with pytest.raises(ValueError, match="timeout_seconds"):
        box.run_tests(timeout_seconds=True)
