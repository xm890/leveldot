"""Download only the public task data listed in the manifest, or check it offline."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("task_files.json")


def verify(file, entry):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {entry['file']}: {digest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("data/downstream"))
    p.add_argument(
        "--check", action="store_true", help="Verify existing files without downloading"
    )
    p.add_argument("--tasks", nargs="+", default=[])
    a = p.parse_args()
    entries = json.loads(MANIFEST.read_text())
    names = {e["name"] for e in entries}
    if set(a.tasks) - names:
        p.error("Valid groups: " + ", ".join(sorted(names)))
    a.dest.mkdir(parents=True, exist_ok=True)
    for item in entries:
        if a.tasks and item["name"] not in a.tasks:
            continue
        dest = a.dest / item["file"]
        if dest.parent != a.dest or not item["url"].startswith(
            (
                "https://huggingface.co/datasets/",
                "https://raw.githubusercontent.com/openai/grade-school-math/",
            )
        ):
            raise ValueError("Unexpected dataset manifest entry")
        if not a.check and not dest.exists():
            with tempfile.TemporaryDirectory(dir=a.dest) as d:
                tmp = Path(d) / "data"
                with urlopen(item["url"], timeout=90) as src, tmp.open("wb") as out:
                    while chunk := src.read(2**20):
                        out.write(chunk)
                verify(tmp, item)
                tmp.replace(dest)
        verify(dest, item)
        print("OK", item["file"])


if __name__ == "__main__":
    main()
