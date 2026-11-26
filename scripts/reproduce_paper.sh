#!/usr/bin/env bash
# Re-runs every evaluation reported in the RGMT paper.
# Data files are NOT distributed with this repository. Point the variables
# below at your local copies before running, e.g.
#   QVI=~/data/QVI_transaction_data.xlsx DH=~/data/transaction_data.csv \
#   ORI=~/data/ori_standard.csv MOON=~/data/moon_standard.csv bash scripts/reproduce_paper.sh
# Each run writes manifest.json, policy_by_case_seed.csv and candidate_trials.csv
# to $OUT/<run>. Full runs take several CPU hours.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-../runs}
mkdir -p "$OUT"
COMMON="--feature-window 30 --seeds 48 49 50"
RGMT="--partial-transfer --align-local-controller"

pair () {  # $1 = run name, rest = arguments; runs reference and RGMT
  name=$1; shift
  python run_quantium_transfer.py "$@" --out "$OUT/${name}_ref"
  python run_quantium_transfer.py "$@" $RGMT --out "$OUT/${name}_rgmt"
}

# 1. Quantium: 28 store-disjoint holdout targets (docs/holdout_round5_ids.json)
if [[ -n "${QVI:-}" ]]; then
  pair quantium --input "$QVI" --cutoffs 190 225 --histories 30 60 90 --ranks 3 $COMMON \
    --target-ids "190:75,36,79,3,72,80,221,93,91,148,119,213,69,223 225:156,133,43,62,63,168,137,232,94,257,259,86,109,270"
fi

# 2. dunnhumby The Complete Journey: 28 store-disjoint holdout targets
if [[ -n "${DH:-}" ]]; then
  pair dunnhumby --dataset dunnhumby --input "$DH" --cutoffs 420 570 --histories 30 60 90 --ranks 3 $COMMON \
    --target-ids "420:450,304,333,400,391,401,335,324,359,388,334,310,361,439 570:443,297,299,432,433,317,320,368,346,441,31582,323,295,363"
fi

# 3. Online Retail II (countries as pseudo-stores; build ORI with convert_online_retail_ii.py)
if [[ -n "${ORI:-}" ]]; then
  pair ori --dataset standard --input "$ORI" --histories 30 60 90 --ranks 3 $COMMON \
    --cutoffs 180 210 240 270 300 330 360 390 420 450 480 510 540 570 600
fi

# 4. Moon Lashes (single donor = Location 1, target = Location 2; build MOON with
#    convert_moon_lashes.py, add --strict for the status-sensitivity check)
if [[ -n "${MOON:-}" ]]; then
  pair moon_a --dataset standard --input "$MOON" --donor-ids 1,1 --target-ids "1348:2" --cutoffs 1348 --histories 30 $COMMON
  pair moon_b --dataset standard --input "$MOON" --donor-ids 1,1 --target-ids "1378:2" --cutoffs 1378 --histories 30 60 $COMMON
  C="1408 1438 1468 1498 1528 1558 1588 1618 1648"
  T=$(for c in $C; do printf "%s:2 " "$c"; done)
  pair moon_c --dataset standard --input "$MOON" --donor-ids 1,1 --target-ids "$T" --cutoffs $C --histories 30 60 90 $COMMON
fi

echo "Runs finished. Analyse with analyze_round5.py, analyze_round4.py and analyze_submission_checks.py (see README)."
