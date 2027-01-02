"""Run every numbered exercise script and report which ones pass."""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = sorted(HERE.glob("[0-9][0-9]_*.py"))

print(f"Found {len(scripts)} exercise scripts.\n")

failures = []
started_all = time.perf_counter()

for index, script in enumerate(scripts, start=1):
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=HERE,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        failures.append(script.name)
        print(
            f"[{index:2d}/{len(scripts)}] {script.name:<35} "
            "TIMEOUT (>180s)"
        )
        continue

    elapsed = time.perf_counter() - started
    if result.returncode == 0:
        print(f"[{index:2d}/{len(scripts)}] {script.name:<35} ok ({elapsed:.1f}s)")
    else:
        failures.append(script.name)
        print(f"[{index:2d}/{len(scripts)}] {script.name:<35} FAIL ({elapsed:.1f}s)")
        output = (result.stderr or result.stdout).strip()
        for line in output.splitlines()[-12:]:
            print(f"      {line}")

total = time.perf_counter() - started_all
passed = len(scripts) - len(failures)
print(f"\nFinished in {total:.1f}s: {passed}/{len(scripts)} passed.")
if failures:
    print("Failed scripts:", ", ".join(failures))
    sys.exit(1)
