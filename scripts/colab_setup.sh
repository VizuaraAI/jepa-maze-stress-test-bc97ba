#!/usr/bin/env bash
# On free Colab:  !git clone <your repo url> && cd <repo> && bash scripts/colab_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
bash scripts/smoke_test.sh
