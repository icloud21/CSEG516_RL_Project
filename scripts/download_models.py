"""Install the requested, checksum-pinned model bundles into this repository."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def check_members(asset, bundle, members):
    if "file_manifest" not in asset:
        return
    index = ROOT / "models" / asset["file_manifest"]
    if hashlib.sha256(index.read_bytes()).hexdigest() != asset["file_manifest_sha256"]:
        raise ValueError("File index checksum mismatch: " + index.name)
    with index.open(encoding="utf-8", newline="") as stream:
        expected = {row["path"]: row["sha256"] for row in csv.DictReader(stream)}
    if len(expected) != len(members) or set(expected) != {m.filename for m in members}:
        raise ValueError("Release members differ from the file index")
    for member in members:
        if hashlib.sha256(bundle.read(member)).hexdigest() != expected[member.filename]:
            raise ValueError("File checksum mismatch: " + member.filename)


def download(asset, destination):
    request = urllib.request.Request(asset["url"], headers={"User-Agent": "kospi-rl-order-sizing/1"})
    checksum = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=180) as source, destination.open("wb") as out:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
            out.write(block)
    if destination.stat().st_size != asset["bytes"] or checksum.hexdigest() != asset["sha256"]:
        raise ValueError("Downloaded size or SHA-256 differs for " + asset["filename"])


def install(asset):
    print("Downloading {} ({:.1f} MB)".format(asset["filename"], asset["bytes"] / 1000000), flush=True)
    with tempfile.TemporaryDirectory(prefix="kospi-models-") as temp:
        zip_path = Path(temp) / "bundle.zip"
        download(asset, zip_path)
        with ZipFile(str(zip_path)) as bundle:
            members = bundle.infolist()
            if len(members) != asset["files"] or sum(m.file_size for m in members) != asset["unpacked_bytes"]:
                raise ValueError("The ZIP layout differs from the release manifest")
            check_members(asset, bundle, members)
            new_files = []
            for member in members:
                name = PurePosixPath(member.filename)
                if (name.is_absolute() or ".." in name.parts or not name.parts or
                        name.parts[0] != "Project" or "\\" in member.filename or ":" in member.filename or
                        member.is_dir() or stat.S_ISLNK(member.external_attr >> 16)):
                    raise ValueError("Invalid model archive path: " + member.filename)
                path = ROOT.joinpath(*name.parts)
                if path.resolve() != path:
                    raise ValueError("A path in the installation tree is a symlink: " + str(path))
                if path.exists():
                    actual, expected = path.read_bytes(), bundle.read(member)
                    same = actual == expected
                    if not same and path.suffix in (".json", ".csv"):
                        same = actual.replace(b"\r\n", b"\n") == expected.replace(b"\r\n", b"\n")
                    if not same:
                        raise FileExistsError("Local file differs from the release: " + str(path))
                else:
                    new_files.append((member, path))
            for member, path in new_files:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as out:
                    temporary = Path(out.name)
                    try:
                        with bundle.open(member) as source:
                            shutil.copyfileobj(source, out)
                    except BaseException:
                        out.close()
                        temporary.unlink()
                        raise
                try:
                    # A completed file becomes visible at once. Never overwrite user changes.
                    os.link(str(temporary), str(path))
                except FileExistsError:
                    if path.read_bytes() != temporary.read_bytes():
                        raise
                finally:
                    temporary.unlink()
    print("Verified SHA-256. Installed {} new files from {}.".format(len(new_files), asset["filename"]))


def main():
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all"] + [a["group"] for a in manifest["assets"]],
                        default="all", help="Select a model group (default: all groups)")
    args = parser.parse_args()
    for asset in manifest["assets"]:
        if args.group in ("all", asset["group"]):
            install(asset)


if __name__ == "__main__":
    main()
