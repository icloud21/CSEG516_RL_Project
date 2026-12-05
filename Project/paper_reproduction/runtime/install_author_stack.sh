#!/usr/bin/env bash
# Rebuild the MKL-based NumPy environment identified inside the author's file URL.
set -euo pipefail
root="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2"
src="$root/py37"
dest="$root/author37"
script_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -e "$src/.sb2-bootstrap-complete" ]]; then
    bash "$script_dir/bootstrap.sh"
fi
if [[ ! -x "$dest/bin/python" ]]; then
    cp -a --reflink=auto "$src" "$dest"
fi
[[ $("$dest/bin/python" -c 'import sys; print(sys.prefix)') == "$dest" ]]
if [[ ! -e "$dest/.author-stack-complete" ]]; then
    "$dest/bin/python" -m pip uninstall -y numpy
    "$dest/bin/python" "$script_dir/install_mpich.py" "$dest" author-numpy
    "$dest/bin/python" -c 'import mkl, numpy; from mpi4py import MPI; assert numpy.__version__ == "1.19.1"; print(numpy.__version__, mkl.get_version_string(), MPI.Get_version())'
    touch "$dest/.author-stack-complete"
fi
if [[ ! -e "$dest/.author-python-complete" ]]; then
    "$src/bin/python" "$script_dir/install_mpich.py" "$dest" author-python
    "$dest/bin/python" -c 'import ctypes, sqlite3, ssl, sys; assert sys.version_info[:3] == (3, 7, 11)'
    touch "$dest/.author-python-complete"
fi
"$dest/bin/python" -m pip freeze > "$root/author-freeze.txt"
printf 'Python: %s\n' "$dest/bin/python"
