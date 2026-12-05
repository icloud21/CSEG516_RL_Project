#!/usr/bin/env bash
# Install the historical CPU stack in a user cache under Linux/WSL.
set -euo pipefail
root="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2"
mkdir -p "$root"
script_dir="$(cd "$(dirname "$0")" && pwd)"
installer=Miniconda3-py37_23.1.0-1-Linux-x86_64.sh
if [[ ! -x "$root/py37/bin/python" ]]; then
    curl --retry 3 -fLsS "https://repo.anaconda.com/miniconda/$installer" -o "$root/$installer"
    checksum=$(python3 - "$installer" <<'PY'
from urllib.request import urlopen
import re, sys
page = urlopen("https://repo.anaconda.com/miniconda/").read().decode()
row = next(r for r in page.split("</tr>") if 'href="{}"'.format(sys.argv[1]) in r)
print(re.search(r"<td>([a-f0-9]{64})</td>", row).group(1))
PY
)
    printf '%s  %s\n' "$checksum" "$root/$installer" | sha256sum -c -
    bash "$root/$installer" -b -p "$root/py37"
fi
python="$root/py37/bin/python"
if ! "$python" -c 'from mpi4py import MPI; MPI.Get_version()' 2>/dev/null; then
    # Bootstrap the MPI C library and Python binding in this private prefix.
    "$python" "$script_dir/install_mpich.py" "$root/py37"
fi
export PATH="$root/py37/bin:$PATH"
export LD_LIBRARY_PATH="$root/py37/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$python" -m pip install --disable-pip-version-check 'pip==23.1.2' 'setuptools==65.6.3' 'wheel==0.38.4'
"$python" -m pip install --disable-pip-version-check -r "$script_dir/core-requirements.txt"
# Stable Baselines imports OpenCV, but does not use it in continuous stock
# trading. The corresponding headless wheel avoids a graphical dependency.
"$python" -m pip install --disable-pip-version-check --no-deps 'stable-baselines==2.10.2'
"$python" -m pip freeze > "$root/core-freeze.txt"
touch "$root/py37/.sb2-bootstrap-complete"
printf 'Python: %s\n' "$python"
