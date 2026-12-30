#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
BLOOD_BIN="${BLOOD:-blood}"

if [ "$(uname)" = Linux ]; then
    tools/shaders.sh
fi

"$BLOOD_BIN" build rmbg.cli.main --release --opt z --lto full -o ./brmbg
