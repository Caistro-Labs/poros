#!/usr/bin/env bash
# Isolate Ming's released Transformers stack and reuse an existing CUDA torch/torchaudio.
set -euo pipefail
root=${1:?staged workdir}
python -m venv --system-site-packages "$root/ming-env"
py="$root/ming-env/bin/python"
"$py" -c 'import torch, torchaudio'
if [[ "${2:-cuda}" != "cpu" ]]; then
    "$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA torch required"'
fi
src=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$root/ming.json")
sed -E '/^(torch|torchaudio)==/d' "$src/requirements.txt" > "$root/requirements-ming.txt"
"$py" -m pip install --disable-pip-version-check -r "$root/requirements-ming.txt" 'peft==0.13.2' 'PyYAML>=6,<7'
