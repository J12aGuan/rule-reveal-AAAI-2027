#!/usr/bin/env bash
# Create the project-root virtual environment and install the pinned,
# tested dependency set. Run from the repository root:
#
#     bash setup_env.sh
#     source .venv/bin/activate
#
# Requirements: CPython 3.12-3.14 (tested with 3.14.0), network access for
# the one-time dependency download from PyPI (everything after environment
# setup runs fully offline), ~1 GB disk for the environment. The pins in
# requirements-lock.txt reproduce the tested package set exactly; they do
# not claim to recreate any other machine's binary/BLAS build byte-for-byte
# (see DOCUMENTATION.md section 8 for what that distinction affects).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" - <<'EOF'
import sys
ok = (3, 12) <= sys.version_info[:2] <= (3, 14)
print(f"detected Python {sys.version.split()[0]} at {sys.executable}"
      + ("" if ok else " -- NOT SUPPORTED"))
raise SystemExit(0 if ok else 1)
EOF
then
    echo "error: this project is tested with CPython 3.14 and supports 3.12-3.14." >&2
    echo "       Install a supported Python and re-run, e.g.:  PYTHON=python3.14 bash setup_env.sh" >&2
    exit 1
fi

"$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install --quiet --upgrade "pip<26"
python -m pip install --quiet -r requirements-lock.txt
python -m pip install --quiet -e benchmark_pipeline --no-deps
python - <<'EOF'
import sys, numpy, pandas, scipy, sklearn
print("environment ready:", sys.version.split()[0], numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__)
EOF
