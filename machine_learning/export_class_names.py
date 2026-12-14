"""Write the alphabetical class order used by Keras flow_from_directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, help="Directory containing one subdirectory per class")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "backend/models/class_names.json")
    args = parser.parse_args()

    labels = sorted(path.name for path in args.dataset_dir.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not labels:
        raise SystemExit("No class directories found.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit("Refusing to overwrite existing labels. Choose --output.")
    args.output.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(labels)} class names to {args.output}")


if __name__ == "__main__":
    main()
