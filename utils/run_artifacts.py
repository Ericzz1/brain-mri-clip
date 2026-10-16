import argparse
import hashlib
import json
from pathlib import Path
import re


def resolve_input(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    return path


def content_id(path):
    path = resolve_input(path)
    digest = hashlib.blake2b(digest_size=20)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mapping_id(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.blake2b(encoded, digest_size=20).hexdigest()


def checkpoint_key(path):
    path = resolve_input(path)
    name = re.sub(r"[^A-Za-z0-9._-]", "-", path.stem).strip("._-")[:48] or "checkpoint"
    return f"{name}_{content_id(path)[:12]}"


def reserve_output_dir(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {path}; choose a new RUN_NAME or OUT_DIR.")
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".run_claim").open("x"):
        pass
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resolve", "key", "reserve"))
    parser.add_argument("path")
    args = parser.parse_args()
    action = {"resolve": resolve_input, "key": checkpoint_key, "reserve": reserve_output_dir}[args.command]
    print(action(args.path))


if __name__ == "__main__":
    main()
