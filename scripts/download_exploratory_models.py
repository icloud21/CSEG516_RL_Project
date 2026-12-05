"""Restore the selected supplementary experiment's checkpoints and training records."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile

from download_models import ROOT, download


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matches(path, digest):
    if checksum(path) == digest:
        return True
    if path.suffix in (".csv", ".json"):
        unix = path.read_bytes().replace(b"\r\n", b"\n")
        return any(hashlib.sha256(data).hexdigest() == digest for data in
                   (unix, unix.replace(b"\n", b"\r\n")))
    return False


def destination(root, name):
    relative = PurePosixPath(name)
    if (relative.is_absolute() or not relative.parts or relative.parts[0] != "Project"
            or ".." in relative.parts or "\\" in name or ":" in name
            or relative.suffix not in (".zip", ".npz", ".json", ".csv")):
        raise ValueError("Invalid experiment file path: " + name)
    path = root.joinpath(*relative.parts)
    if path.resolve() != path:
        raise ValueError("Symlink in experiment destination: " + name)
    return path


def install(path, data, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
        except BaseException:
            handle.close()
            tmp.unlink()
            raise
    try:
        try:
            os.link(str(tmp), str(path))
        except FileExistsError:
            if not matches(path, digest):
                raise FileExistsError("Existing experiment file differs: " + str(path))
    finally:
        tmp.unlink()


def main():
    metadata = ROOT / "experiments"
    info = json.loads((metadata/"model-manifest.json").read_text(encoding="utf-8"))
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--group", choices=["all"]+list(info["groups"]))
    action.add_argument("--list", action="store_true", help="List the available experiments")
    p.add_argument("--asset-dir", type=Path, help="Read the listed release ZIPs from this local folder")
    p.add_argument("--output", type=Path, default=ROOT, help="Repository root, or a separate directory")
    args = p.parse_args()
    if args.list:
        for name, g in info["groups"].items():
            print("{}: {} model paths, {} distinct checkpoint files".format(name,g["model_paths"],g["model_blobs"]))
        return
    index = metadata / info["index"]
    if checksum(index) != info["index_sha256"]:
        raise ValueError("Exploratory model path index checksum mismatch")
    assets = {a["filename"]:a for a in info["assets"]}
    root = args.output.resolve()
    targets = {}
    existing = 0
    with gzip.open(str(index),"rt",newline="",encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if args.group not in ("all",row["group"]):
                continue
            name, digest = row["asset"], row["sha256"]
            if name not in assets or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Invalid asset reference")
            path = destination(root, row["path"])
            if path.exists():
                if not matches(path, digest):
                    raise FileExistsError("Existing experiment file differs: " + str(path))
                existing += 1
                continue
            targets.setdefault(name,{}).setdefault(digest,[]).append(path)
    restored = 0
    for name, blobs in targets.items():
        asset = assets[name]
        print("{} ({:.1f} MB)".format(name,asset["bytes"]/1e6),flush=True)
        with tempfile.TemporaryDirectory(prefix="kospi-exploration-") as temp:
            if args.asset_dir:
                archive = args.asset_dir / name
                if archive.stat().st_size != asset["bytes"] or checksum(archive) != asset["sha256"]:
                    raise ValueError("Release asset checksum mismatch: " + name)
            else:
                archive = Path(temp) / name
                download(asset,archive)
            with ZipFile(str(archive)) as bundle:
                members = bundle.namelist()
                if len(members) != asset["blobs"] or len(set(members)) != len(members):
                    raise ValueError("Unexpected blob count: " + name)
                for digest, paths in blobs.items():
                    payload = bundle.read(digest)
                    if hashlib.sha256(payload).hexdigest() != digest:
                        raise ValueError("Model or record checksum mismatch: " + digest)
                    for path in paths:
                        install(path,payload,digest)
                        restored += 1
    print("Verified {} existing files and restored {} files.".format(existing,restored))


if __name__ == "__main__":
    main()
