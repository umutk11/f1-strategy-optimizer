import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_tests", ROOT / "scripts" / "run_tests.py")
run_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_tests)


def test_find_test_files_lists_only_test_modules_sorted(tmp_path):
    for name in ["test_b.py", "test_a.py", "helper.py", "conftest.py"]:
        (tmp_path / name).write_text("")
    assert [p.name for p in run_tests.find_test_files(tmp_path)] == ["test_a.py", "test_b.py"]


def test_find_test_files_covers_this_file():
    assert Path(__file__).resolve() in [p.resolve() for p in run_tests.find_test_files(ROOT / "tests")]


def test_summary_line_is_the_last_non_empty_line():
    assert run_tests.summary_line("a\n3 passed in 0.1s\n\n") == "3 passed in 0.1s"
    assert run_tests.summary_line("") == ""


def test_main_passes_and_fails_by_file_result(monkeypatch, capsys):
    files = [Path("test_ok.py"), Path("test_bad.py"), Path("test_empty.py")]
    codes = {"test_ok.py": 0, "test_bad.py": 1, "test_empty.py": 5}
    monkeypatch.setattr(run_tests, "find_test_files", lambda _: files)
    monkeypatch.setattr(run_tests, "run_file", lambda p, extra: (p, codes[p.name], 0.0, "out"))
    assert run_tests.main(["--workers", "2"]) == 1
    out = capsys.readouterr().out
    assert "FAIL test_bad.py" in out and "2/3 files passed" in out

    codes["test_bad.py"] = 0
    assert run_tests.main([]) == 0
