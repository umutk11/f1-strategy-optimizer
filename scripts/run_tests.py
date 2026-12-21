"""Run every test file as its own pytest process, several at a time.

The suite takes 4-5 minutes in one process and about 1.5 minutes this way.
Usage: python scripts/run_tests.py [--workers N] [extra pytest args...]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_test_files(tests_dir: Path) -> list[Path]:
    return sorted(tests_dir.glob("test_*.py"))


def run_file(path: Path, extra_args: list[str]) -> tuple[Path, int, float, str]:
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(path), "-q", *extra_args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return path, proc.returncode, time.perf_counter() - start, proc.stdout + proc.stderr


def summary_line(output: str) -> str:
    lines = [line for line in output.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args, extra = parser.parse_known_args(argv)

    files = find_test_files(ROOT / "tests")
    start = time.perf_counter()
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        # Pytest exits with 5 when a file has no tests, e.g. under a -k filter.
        for path, code, seconds, output in pool.map(lambda p: run_file(p, extra), files):
            ok = code in (0, 5)
            print(f"{'ok  ' if ok else 'FAIL'} {path.name:<32} {seconds:6.1f} s  {summary_line(output)}")
            if not ok:
                failed.append((path, output))

    for path, output in failed:
        print(f"\n===== {path.name} =====\n{output}")
    print(f"\n{len(files) - len(failed)}/{len(files)} files passed in {time.perf_counter() - start:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
