#!/usr/bin/env python3

import json
import os
import shutil
import subprocess
import tempfile
import time

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOXALFA = "voxalfa"
EXTRACTED = ROOT / "extracted"
CONVERTED = ROOT / "converted"
LINKED = ROOT / "linked"


def voxalfa(*args: str):
    return subprocess.run([VOXALFA, *args], capture_output=True, text=True)


def check_file(file: Path) -> bool:
    return voxalfa("check", str(file)).returncode == 0


def convert_file(file: Path) -> bool:
    result = voxalfa("check", str(file))

    if result.returncode != 0:
        return False

    target = CONVERTED / file.relative_to(EXTRACTED)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(file, target)
    return True


def process_file(file: Path) -> tuple[str, Path | None]:
    source = file.relative_to(EXTRACTED)
    target = CONVERTED / source
    annotated = target.with_suffix(".annotated.vfa")

    result = voxalfa(
        "link", "--annotate", "-o", str(annotated), str(target)
    )

    if result.returncode != 0 or not annotated.exists():
        return "annotate_error", None

    tokens = file.with_suffix(".tokens.json")

    if not tokens.exists():
        return "no_tokens", None

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / file.name
        result = voxalfa(
            "link", "-o", str(output), "-t", str(tokens), str(target)
        )

        if result.returncode != 0:
            stderr = result.stderr.lower()

            if "token(s) missing" in stderr:
                return "underfit", None
            if "extra token(s)" in stderr:
                return "overfit", None
            return "link_error", None

        if "warning:" in result.stderr.lower():
            return "partial", None

        if not output.exists():
            return "link_error", None

        if not check_file(output):
            return "check_failed", None

        destination = LINKED / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(output), destination)

    return "linked", destination


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()

    shutil.rmtree(CONVERTED, ignore_errors=True)
    shutil.rmtree(LINKED, ignore_errors=True)
    CONVERTED.mkdir(parents=True)
    LINKED.mkdir(parents=True)

    start = time.perf_counter()
    files = sorted(
        file
        for file in EXTRACTED.rglob("*.vfa")
        if not file.name.endswith(".annotated.vfa")
    )
    stats = Counter()

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        converted = list(pool.map(convert_file, files))

    valid = [file for file, ok in zip(files, converted) if ok]
    stats["skipped"] = len(files) - len(valid)

    if valid:
        paths = [str(CONVERTED / file.relative_to(EXTRACTED)) for file in valid]
        result = voxalfa("format", *paths)

        if result.returncode != 0:
            raise SystemExit("error: could not format converted files")

    linked_files = []

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(process_file, file) for file in valid]

        for future in as_completed(futures):
            outcome, destination = future.result()
            stats[outcome] += 1

            if destination is not None:
                linked_files.append(destination)

    if linked_files:
        result = voxalfa("format", *[str(path) for path in linked_files])

        if result.returncode != 0:
            raise SystemExit("error: could not format linked files")

    elapsed = time.perf_counter() - start
    linked = stats["linked"]
    total = len(valid)
    rate = linked / total * 100 if total else 0

    print(f"Finished in {elapsed:.2f}s")
    print(f"  Extracted:  {len(files)}")
    print(f"  Skipped:    {stats['skipped']}")
    print(f"  Converted:  {total}")
    print(f"  Annotated:  {total - stats['annotate_error']}/{total}")
    print(f"  Tokens:     {total - stats['no_tokens']}/{total}")
    print(f"  Linked:     {linked}/{total} ({rate:.2f}%)")
    print(f"  Partial:    {stats['partial']}")
    print(f"  Underfit:   {stats['underfit']}")
    print(f"  Overfit:    {stats['overfit']}")
    print(f"  Check fail: {stats['check_failed']}")
    print(f"  Errors:     {stats['link_error'] + stats['annotate_error']}")

    return 0


if __name__ == "__main__":
    SystemExit(main())
