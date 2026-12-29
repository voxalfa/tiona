#!/usr/bin/env python3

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

DATASETS = {
    "ffpm": {"annotate": True, "link": True},
    "antema": {"annotate": True, "link": False},
}


class Builder:
    def __init__(self, root: Path):
        self.root = root
        self.extracted = root / "extracted"
        self.converted = root / "converted"
        self.linked = root / "linked"

    def run(self, *args: str):
        return subprocess.run([VOXALFA, *args], capture_output=True, text=True)

    def files(self) -> list[Path]:
        return sorted(
            file
            for file in self.extracted.rglob("*.vfa")
            if not file.name.endswith(".annotated.vfa")
        )

    def check(self, file: Path) -> bool:
        return self.run("check", str(file)).returncode == 0

    def format(self, files: list[Path]):
        if files and self.run("format", *[str(file) for file in files]).returncode != 0:
            raise SystemExit("error: could not format files")

    def convert(self, files: list[Path], jobs: int) -> list[Path]:
        shutil.rmtree(self.converted, ignore_errors=True)
        self.converted.mkdir(parents=True)

        def convert_file(file: Path) -> bool:
            if not self.check(file):
                return False

            target = self.converted / file.relative_to(self.extracted)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            return True

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            converted = list(pool.map(convert_file, files))

        valid = [file for file, ok in zip(files, converted) if ok]
        self.format(
            [self.converted / file.relative_to(self.extracted) for file in valid]
        )
        return valid

    def annotate_file(self, file: Path) -> bool:
        target = self.converted / file.relative_to(self.extracted)
        annotated = target.with_suffix(".annotated.vfa")
        result = self.run(
            "link", "--annotate", "-o", str(annotated), str(target)
        )
        return result.returncode == 0 and annotated.exists()

    def annotate(self, files: list[Path], jobs: int) -> int:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            annotated = list(pool.map(self.annotate_file, files))
        return sum(annotated)


def link_file(builder: Builder, file: Path) -> tuple[str, Path | None]:
    source = file.relative_to(builder.extracted)
    target = builder.converted / source

    if not builder.annotate_file(file):
        return "annotate_error", None

    tokens = file.with_suffix(".tokens.json")

    if not tokens.exists():
        return "no_tokens", None

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / file.name
        result = builder.run(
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

        if not builder.check(output):
            return "check_failed", None

        destination = builder.linked / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(output), destination)

    return "linked", destination


def link_files(builder: Builder, valid: list[Path], jobs: int, stats: Counter):
    shutil.rmtree(builder.linked, ignore_errors=True)
    builder.linked.mkdir(parents=True)
    linked_files = []

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(link_file, builder, file) for file in valid]

        for future in as_completed(futures):
            outcome, destination = future.result()
            stats[outcome] += 1

            if destination is not None:
                linked_files.append(destination)

    builder.format(linked_files)


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()

    config = DATASETS[args.dataset]
    builder = Builder(ROOT / args.dataset)
    start = time.perf_counter()
    files = builder.files()
    valid = builder.convert(files, args.jobs)
    stats = Counter(skipped=len(files) - len(valid))

    if config["link"]:
        link_files(builder, valid, args.jobs, stats)
        annotated = len(valid) - stats["annotate_error"]
    else:
        annotated = builder.annotate(valid, args.jobs) if config["annotate"] else 0

    elapsed = time.perf_counter() - start
    linked = stats["linked"]
    total = len(valid)
    rate = linked / total * 100 if total else 0

    print(f"Finished in {elapsed:.2f}s")
    print(f"  Extracted:  {len(files)}")
    print(f"  Skipped:    {stats['skipped']}")
    print(f"  Converted:  {total}")
    print(f"  Annotated:  {annotated}/{total}")

    if config["link"]:
        print(f"  Tokens:     {total - stats['no_tokens']}/{total}")
        print(f"  Linked:     {linked}/{total} ({rate:.2f}%)")
        print(f"  Partial:    {stats['partial']}")
        print(f"  Underfit:   {stats['underfit']}")
        print(f"  Overfit:    {stats['overfit']}")
        print(f"  Check fail: {stats['check_failed']}")
        print(f"  Errors:     {stats['link_error'] + stats['annotate_error']}")
    else:
        print(f"  Errors:     {total - annotated}")

    return 0


if __name__ == "__main__":
    SystemExit(main())
