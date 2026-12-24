#!/usr/bin/env python3

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOXALFA = "voxalfa"


def main():
    for dataset in sorted(ROOT.iterdir()):
        source = dataset / "extracted"

        if not source.is_dir():
            continue

        destination = dataset / "dist"
        shutil.rmtree(destination, ignore_errors=True)
        destination.mkdir(parents=True)

        valid = []
        skipped = 0

        for file in sorted(source.rglob("*.vfa")):
            result = subprocess.run(
                [VOXALFA, "check", str(file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            if result.returncode != 0:
                skipped += 1
                continue

            target = destination / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            valid.append(target)

        if valid:
            paths = [str(path) for path in valid]
            subprocess.run([VOXALFA, "format", *paths], check=True)

        print(f"{dataset.name}: {len(valid)} valid, {skipped} skipped")


if __name__ == "__main__":
    main()
