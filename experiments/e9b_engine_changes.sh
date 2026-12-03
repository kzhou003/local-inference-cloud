#!/usr/bin/env bash
# E9b: two operator change requests through plan -> validate -> canary -> benchmark gate.
#   bad:    --enforce-eager (no CUDA graphs)   -> expect ROLLED_BACK on the TPOT gate
#   benign: --max-num-seqs=48                  -> expect PROMOTED and a rolling update of the stable pods
set -euo pipefail
cd "$(dirname "$0")/.."
for ov in '{"engine":{"enforce-eager":true}}' '{"engine":{"max-num-seqs":"48"}}'; do
  out=$(bin/lic ev plan --override "$ov" ${RETRY:+--retry $RETRY} | grep -v state=); echo "$out"
  v=$(echo "$out" | grep -o 'plan ds-[0-9a-f]*' | head -1 | cut -d' ' -f2)
  bin/lic ev reconcile --version "$v" --bench-n 120 | grep -v state=
done
bin/lic ev ledger --kind plan | grep -v state= | cut -c1-220
