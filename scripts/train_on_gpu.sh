#!/usr/bin/env bash
# Trains the three models on the computer with the graphics card (Ubuntu, or WSL 2 on Windows). Run it on that computer.
# It fetches the project from the development computer, trains, then brings back the models and the notebooks.
# Usage: bash train_on_gpu.sh user@dev-computer [project path on the dev computer]
set -euo pipefail
dev=${1:?usage: bash train_on_gpu.sh user@dev-computer [project path]}
project=${2:-Documents/personal-projects/ai-aim-mapping}
notebooks=(notebooks/04_placement.ipynb notebooks/05_rhythm.ipynb notebooks/06_intensity.ipynb)   # 06 needs the two other models
models=(models/placement.pt models/rhythm.pt models/intensity.pt)
mkdir -p ~/aim-gpu && cd ~/aim-gpu

link=$(mktemp -u)
ssh -o ServerAliveInterval=30 -M -S "$link" -fN "$dev"   # a single connection, so a single password
trap 'ssh -S "$link" -O exit "$dev" 2>/dev/null || true' EXIT

echo "== copying the project (about 300 MB the first time)"
rsync -a -e "ssh -S $link" --include='/aim_mapper/' --include='/aim_mapper/*.py' --include='/data/' --include='/data/*.npz' \
    --include='/models/' --include='/models/*.npz' --include='/notebooks/' --include='/notebooks/0[456]_*.ipynb' --exclude='*' "$dev:$project/" .

if [ ! -e .venv/ok ]; then
    echo "== installing (long, only the first time)"
    python3 -m venv .venv
    .venv/bin/pip install -q torch numpy pandas scipy matplotlib nbconvert ipykernel
    touch .venv/ok
fi
.venv/bin/python -c "import torch; print('== card:', torch.cuda.get_device_name(0), round(torch.cuda.mem_get_info()[1] / 1e9), 'GB')"

rm -f "${models[@]}"   # otherwise the notebooks load them instead of training
export PYTHONPATH=$PWD
for n in "${notebooks[@]}"; do
    echo "== $n"
    time .venv/bin/python -m nbconvert --to notebook --execute --inplace "$n"
done

echo "== sending back (the previous versions go to ${project##*/}-archive, next to the project)"
rsync -aR -e "ssh -S $link" --backup --backup-dir="../${project##*/}-archive/before-$(date +%F-%Hh%M)" "${models[@]}" "${notebooks[@]}" "$dev:$project/"
echo "Done."
