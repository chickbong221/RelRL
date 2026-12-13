# Sourced from the repository root by the scripts in this folder.
# Set SO101_DATA (episodes + converted data) and HF_HOME (SmolVLA cache) in your
# environment before submitting, e.g.
#   export SO101_DATA=$HOME/data/so101
#   export HF_HOME=$HOME/.cache/huggingface
: "${SO101_DATA:=$HOME/data/so101}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p data "$SO101_DATA/sim_vla_real"
ln -sfn "$SO101_DATA/sim_vla_real" data/sim_vla_real
