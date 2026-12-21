#!/usr/bin/env bash
set -euo pipefail
root=${1:?staged workdir}
# Without pip: the parent's pip installs into it, so a Python without ensurepip (Colab) works too.
python -m venv --system-site-packages --without-pip "$root/vox-env"
py="$root/vox-env/bin/python"
pip=(python -m pip --python "$py")
if ! python -m pip --version >/dev/null 2>&1; then
    # A venv uv made has no pip: uv puts one in the worker, whose pip sees the .pth paths below.
    uv pip install --python "$py" pip
    pip=("$py" -m pip)
fi
# A venv created inside a Poros venv otherwise loses the parent's CUDA build.
# .pth entries are searched after the worker's own packages.
if ! "$py" -c 'import torch, torchaudio' 2>/dev/null && python -c 'import torch, torchaudio' 2>/dev/null; then
    python - "$py" <<'PYTHON'
import site
import subprocess
import sys
from pathlib import Path

worker_site = Path(subprocess.check_output(
    [sys.argv[1], "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
).strip())
parents = [str(Path(p).resolve()) for p in site.getsitepackages() if Path(p).is_dir()]
(worker_site / "poros-host-torch.pth").write_text("\n".join(parents) + "\n")
PYTHON
fi
if ! "$py" -c 'import torch, torchaudio' 2>/dev/null; then
    index=${POROS_TORCH_INDEX_URL:-}
    if [[ -z "$index" && "${2:-cuda}" == cpu ]]; then
        index="https://download.pytorch.org/whl/cpu"
    fi
    args=()
    if [[ -n "$index" ]]; then args=(--index-url "$index"); fi
    "${pip[@]}" install "${args[@]}" 'torch>=2.5' 'torchaudio>=2.5'
fi
if [[ "${2:-cuda}" != "cpu" ]]; then
    "$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA torch required"'
fi
# The qualification invokes the model and packer directly; Gradio and denoising are optional.
"${pip[@]}" install 'transformers>=4.46,<5' 'datasets>=3,<4' 'pydantic>=2' \
    'librosa>=0.10' einops safetensors accelerate argbind tensorboard soundfile sentencepiece protobuf
# The public dataset API uses the released upstream model and training packer.
# Web UI and text normalization are not used by this worker.
"${pip[@]}" install --no-deps 'voxcpm==2.0.3'
"$py" -c 'from voxcpm.model.voxcpm2 import VoxCPM2Model; from voxcpm.training.packers import AudioFeatureProcessingPacker'
echo "export POROS_VOXCPM_PYTHON=\"$(cd "$root/vox-env/bin" && pwd)/python\""
