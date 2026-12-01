"""Verify every extracted MPSVV analytic PLY against a native frame manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(directory, manifest):
    frames = json.loads(manifest.read_text())["frames"]
    for row in frames:
        name = f"frame_{row['frame']:06d}.ply"
        p = directory / name
        if p.stat().st_size != row['bytes']:
            raise ValueError(f"Length mismatch: {name}")
        with p.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['sha256']:
            raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"{len(frames)} verified frames in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--manifest', type=Path, help='Defaults to frames.json in directory')
    args = parser.parse_args()
    verify(args.directory, args.manifest or args.directory / 'frames.json')
