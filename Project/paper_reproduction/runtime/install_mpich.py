"""Install selected historical Anaconda binaries into a private prefix."""
import hashlib
import json
import os
import shutil
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import zstandard


prefix = Path(sys.argv[1]).resolve()
cache = prefix.parent


@contextmanager
def archive(path):
    if path.name.endswith(".conda"):
        with ZipFile(str(path)) as packed:
            payload = next(n for n in packed.namelist() if n.startswith("pkg-"))
            with packed.open(payload) as src, zstandard.ZstdDecompressor().stream_reader(src) as reader, tarfile.open(fileobj=reader, mode="r|") as tar:
                yield tar
    else:
        with tarfile.open(str(path)) as tar:
            yield tar


def install(package, version, filter_name=None, extension=".tar.bz2"):
    url = "https://api.anaconda.org/release/anaconda/{}/{}".format(package, version)
    release = json.loads(urlopen(url, timeout=60).read())
    choices = [row for row in release["distributions"]
               if row["basename"].startswith("linux-64/")
               and row["basename"].endswith(extension)
               and "-external_" not in row["basename"]]
    if filter_name:
        choices = [row for row in choices if filter_name in row["basename"]]
    if not choices:
        raise RuntimeError("No matching build: {} {} {}".format(package, version, filter_name))
    row = sorted(choices, key=lambda r: r["attrs"]["build_number"])[0]
    name = row["basename"].split("/")[-1]
    dest = cache / name
    download = "https://repo.anaconda.com/pkgs/main/" + row["basename"]
    with urlopen(download, timeout=120) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)
    wanted = row.get("sha256") or row["md5"]
    algo = "sha256" if len(wanted) == 64 else "md5"
    digest = hashlib.new(algo)
    with dest.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    if digest.hexdigest() != wanted:
        raise ValueError("archive digest mismatch: " + name)
    # Only regular files or in-tree links and directories in trusted packages.
    with archive(dest) as tar:
        for member in tar:
            if member.name.startswith("info/") or member.name == "info":
                continue
            target = (prefix / member.name).resolve()
            if os.path.commonpath([str(prefix), str(target)]) != str(prefix):
                raise ValueError(member.name)
            if member.issym() or member.islnk():
                base = (prefix / member.name).parent if member.issym() else prefix
                if os.path.commonpath([str(prefix), str((base / member.linkname).resolve())]) != str(prefix):
                    raise ValueError(member.linkname)
            existing = prefix / member.name
            if not member.isdir() and os.path.lexists(str(existing)):
                existing.unlink()
            tar.extract(member, str(prefix))
    print(name, wanted, row["attrs"].get("depends"), flush=True)


if len(sys.argv) > 2 and sys.argv[2] == "author-python":
    install("libffi", "3.3", extension=".conda")
    install("python", "3.7.11", "h12debd9_0", ".conda")
elif len(sys.argv) > 2 and sys.argv[2] == "author-numpy":
    for name, version, build in (
            ("intel-openmp", "2020.2", "-254."),
            ("mkl", "2020.2", "-256."),
            ("mkl-service", "2.3.0", "py37he8ac12f_0"),
            ("numpy-base", "1.19.1", "py37hfa32c7d_0"),
            ("numpy", "1.19.1", "py37hbc911f0_0"),
            ("mkl_fft", "1.2.0", "py37h23d657b_0"),
            ("mkl_random", "1.1.0", "py37hd6b4f25_0"),
            ("mpi4py", "3.0.3", "py37hf046da1_1")):
        install(name, version, build, ".conda")
else:
    install("libgfortran-ng", "7.3.0", extension=".conda")
    install("mpich", "3.3.2")
    install("mpi4py", "3.0.3", "py37")
