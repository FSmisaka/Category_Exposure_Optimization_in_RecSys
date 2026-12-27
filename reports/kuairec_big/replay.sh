#!/usr/bin/env bash
# Run from the repository root. Generated files stay under the ignored results/ tree.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
scripts="$repo/reports/kuairec_big"
raw=$(realpath "${1:?KuaiRec 2.0 data directory required}")
author=$(realpath "${2:?MDPP_Forest-main directory required}")
mode=${3:-full}
[[ "$mode" == full || "$mode" == cross-fc ]] || { echo "Use full or cross-fc" >&2; exit 2; }
test -f "$author/CTL/CTL_MT_testFC.py"
work="$repo/results/kuairec_big"
mkdir -p "$work"
cd "$work"
if [[ ! -e team.zip ]]; then
    git -C "$repo" archive --format=zip -o "$work/team.zip" HEAD src
fi
python -m zipfile -e team.zip .
if [[ ! -e MDPP_Forest-main ]]; then ln -s "$author" MDPP_Forest-main; fi
[[ "$(realpath MDPP_Forest-main)" == "$author" ]]
cp "$scripts"/*.py .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS="${WORKERS:-4}"
if [[ ! -e sources.json ]]; then python -B "$scripts/export_data.py" "$raw"; fi
for seed in 42 71 103 137 211; do
    if [[ ! -e logs/$seed/manifest.json ]]; then
        python -B build_big.py --seed "$seed" --workers "$WORKERS"
    fi
    if [[ "$mode" == cross-fc ]]; then
        python -B -u run_big.py --mode full --seed "$seed" --device "${DEVICE:-cpu}" \
            --models sasrec caser wide_deep deepfm --methods FC \
            --exposures preference preference-popularity --output fc_cross
    else
        python -B -u run_big.py --mode full --seed "$seed" --device "${DEVICE:-cuda}" \
            --models wide_deep dcn deepfm autoint din dien sasrec caser
    fi
done
if [[ "$mode" == cross-fc ]]; then
    python -B -u cross_fc.py --fit-controls
    exit 0
fi
python -B verify_all.py 42 71 103 137 211
python -B -u uplift_big.py | tee uplift_big.log
sha256sum up[0-9]*.csv up[0-9]*.json up_manifest.json uplift_big.log uplift_big.py > up_hashes.txt
python -B verify_uplift.py small.npz .
