#!/bin/sh
set -eu
AUDIT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(dirname "$AUDIT_ROOT")
PYTHON="$PROJECT_ROOT/v2/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Missing existing v2 environment: $PYTHON" >&2
    exit 1
fi
AUDIO_ROOT="${DEL_GAIN_AUDIO:-$PROJECT_ROOT/v2/data}"
if ! "$PYTHON" - "$PROJECT_ROOT" "$AUDIO_ROOT" <<'PY'
from pathlib import Path
import csv,sys
project,data=map(Path,sys.argv[1:])
with (project/'DEL-Valve-v2/results/split.csv').open() as f:
    missing=[r['file'] for r in csv.DictReader(f) if r['plan']=='original' and not (data/r['file']).exists()]
sys.exit(bool(missing))
PY
then
    echo "Retrieving missing selected audio with the existing project fetcher."
    "$PYTHON" "$PROJECT_ROOT/DEL-Valve-v2/fetch_audio.py" "$AUDIT_ROOT/audio-cache"
    AUDIO_ROOT="$AUDIT_ROOT/audio-cache/data"
fi
"$PYTHON" -u "$AUDIT_ROOT/run_audit.py" --data "$AUDIO_ROOT"
"$PYTHON" "$AUDIT_ROOT/verify.py"
"$PYTHON" "$AUDIT_ROOT/build_report.py"
"$PYTHON" "$AUDIT_ROOT/browser_qa.py"
echo "Offline HTML: $AUDIT_ROOT/START-HERE.html"
