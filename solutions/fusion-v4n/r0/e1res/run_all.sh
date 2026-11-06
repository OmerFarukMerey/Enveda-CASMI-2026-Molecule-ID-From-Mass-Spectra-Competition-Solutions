#!/usr/bin/env bash
# Run every author producer step of the four engine-1 res tables in README order, sequentially, at most 4 processes.
#   bash solutions/fusion-v4n/r0/e1res/run_all.sh [step-prefix ...]   (no argument = all steps)
# Needs setup_root.py first. A failing step is recorded and the chain continues (its dependants then fail fast).
cd "$(dirname "$0")/../../../.." || exit 1
source .venv/bin/activate
R=solutions/fusion-v4n/r0/e1res/run_step.py
FE=work/analysis/fe_v4
C3=work/analysis/class3_v2
steps=(
  "analog_struct.rec|python $FE/res_analog_struct.py --step rec --procs 4"
  "analog_struct.str|python $FE/res_analog_struct.py --step str --procs 4"
  "frag2.caps|python $FE/res_frag2.py --step caps --procs 4"
  "frag2.f1|python $FE/res_frag2.py --step f1 --procs 4"
  "fragnet.rec|python $FE/res_fragnet.py --step rec --procs 4"
  "fragnet.sets|python $FE/res_fragnet.py --step sets --nspec 32000 --seed 0"
  "fragnet.countA|python $FE/res_fragnet.py --step countA --procs 4"
  "fragnet.featB|python $FE/res_fragnet.py --step featB --procs 4"
  "fragnet.fitA|python $FE/res_fragnet.py --step fitA"
  "fragnet.fitB|python $FE/res_fragnet.py --step fitB --procs 4"
  "derivation.build|python $C3/priors_build.py build 30000"
  "derivation.tables|python $C3/priors_build.py tables"
  "derivation.res|python $FE/res_derivation.py"
)
for s in "${steps[@]}"; do
  name="${s%%|*}"; cmd="${s#*|}"
  if [ $# -gt 0 ]; then
    keep=0; for p in "$@"; do [[ "$name" == "$p"* ]] && keep=1; done
    [ $keep -eq 1 ] || continue
  fi
  echo "=== $name: $cmd"
  # shellcheck disable=SC2086
  python $R --name "$name" -- $cmd || echo "=== $name FAILED"
done
echo "=== chain done"
