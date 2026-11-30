#!/bin/bash
# DAPO self-test: re-checks the installed verl against the DAPO reference implementation.
# Run it once after installing the environment, and again after any verl / vLLM / torch change.
# CPU only (no GPU needed), about 3 minutes; --mutants adds the mutation tests (~25 min).
#
# Usage: dapo/selftest.sh [--mutants] [OUT_DIR]
# Needs the same Python environment as dapo/train.sh.
# PASS means:
#   - every DAPO component of the installed verl matches the paper-only oracle (dapo_check/oracle.py),
#     the official DAPO scorer and miles' loss;
#   - the gradient does not depend on the DP / micro-batch split;
#   - the launcher's overrides compose into a DAPO config;
#   - the probes install lazily;
#   - with --mutants: each of 12 injected bugs is caught.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SMOE_REPO=${SMOE_REPO:-$(dirname "$HERE")}
export PYTHONPATH=$SMOE_REPO:${PYTHONPATH:-}
MUTANTS=0; [[ ${1:-} == --mutants ]] && { MUTANTS=1; shift; }
OUT=${1:-${TMPDIR:-/tmp}/dapo_selftest_$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"; export DAPO_REPORT_DIR=$OUT/report
cd "$SMOE_REPO"
python -m dapo_check.preflight --help > /dev/null || { echo "dapo_check not importable"; exit 1; }
python -c "import verl, vllm, torch; print('verl', verl.__file__, '| vllm', vllm.__version__, '| torch', torch.__version__)"
echo "=== DAPO checks (L1 components, L2 aggregation incl. gloo ranks, L4a config, L4b probes)"
python -m pytest tests/dapo -q -p no:cacheprovider -rfE > "$OUT/selftest.log" 2>&1
rc=$?
tail -15 "$OUT/selftest.log"
if [[ $rc -ne 0 ]]; then echo "SELFTEST FAILED (rc=$rc): see $OUT/selftest.log; do not train with this environment"; exit 1; fi
if [[ $MUTANTS == 1 ]]; then
  echo "=== mutation tests: each injected bug must be caught"
  bad=0
  for m in swap_eps symmetric_clip seq_mean local_tokens no_std no_mean overlong_off overlong_sign filter_reward filter_off legacy_reward_keys lenient_reward; do
    DAPO_MUTANT=$m python -m pytest tests/dapo -q -p no:cacheprovider -k "not l2b" > "$OUT/mutant_$m.log" 2>&1
    r=$?; v=$([[ $r -eq 1 ]] && echo caught || echo "NOT CAUGHT (rc=$r)"); [[ $r -eq 1 ]] || bad=1
    printf "  %-20s %s\n" "$m" "$v"
  done
  [[ $bad -eq 0 ]] || { echo "SELFTEST FAILED: a mutant was not caught"; exit 1; }
fi
echo "SELFTEST PASSED ($OUT)"
