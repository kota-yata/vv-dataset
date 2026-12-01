"""Fetch, SHA-256-check and extract the matching releases for MPSVV v1.3."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def fetch(record, cache):
    path = cache / record["filename"]
    if path.is_file() and path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]:
        return path
    temporary = path.with_suffix(".download")
    request = urllib.request.Request(record["url"], headers={"User-Agent": "MPSVV-download/1.3"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as sink:
        while chunk := response.read(1024 * 1024):
            sink.write(chunk)
    if temporary.stat().st_size != record["bytes"] or digest(temporary) != record["sha256"]:
        temporary.unlink()
        raise IOError(f"Archive checksum mismatch for {record['filename']}")
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequences", nargs="+", choices=["gz", "dg", "long360"], default=["gz", "dg", "long360"])
    parser.add_argument("--layers", nargs="+", choices=["native", "points", "rgb"], default=["native", "points", "rgb"])
    parser.add_argument("--frame", type=int, help="Fetch only the block containing this zero-based frame per sequence.")
    parser.add_argument("--list", action="store_true", help="List the download plan and byte total.")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "data/downloads-v1.3.json").read_bytes())
    rows = [r for r in catalog["archives"] if r["sequence"] in args.sequences and r["layer"] in args.layers
            and (args.frame is None or r["start"] <= args.frame < r["stop"])]
    if not rows:
        parser.error("No matching sequence, layer and frame range.")
    print(f"{len(rows)} archive(s), {sum(r['bytes'] for r in rows):,} bytes")
    for row in rows:
        print(f"{row['sequence']} {row['layer']} [{row['start']}, {row['stop']})  {row['filename']}", flush=True)
        if args.list:
            continue
        cache = args.output / "archives"
        cache.mkdir(parents=True, exist_ok=True)
        archive = fetch(row, cache)
        destination = args.output / ("surfaces" if row["layer"] == "native" else "optical")
        destination.mkdir(parents=True, exist_ok=True)
        # The manifest digest authenticates the archives listed for this version.
        subprocess.run(["tar", "-xf", str(archive.resolve()), "-C", str(destination.resolve())], check=True)


if __name__ == "__main__":
    main()
