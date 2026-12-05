#!/usr/bin/env bash
# Run one plan of the packet-level check in OMNeT++ 6.4.0 + INET 4.7.0.
#
#   bash run_plan.sh <plan> [sim-time-limit] [folder]
#   e.g. bash run_plan.sh s1000_A                          (full run, fanet_validation/)
#        bash run_plan.sh s1000_A 60s fanet_validation_300x120
#
# Run from any directory. <folder> (default fanet_validation) is a folder next
# to this script holding omnetpp.ini, FanetValidation.ned, plans.ini and the
# plan's trace in traces/ (written by exporter_plans.py; --out for another). Needs opp_env with
# inet-4.7.0 installed; OPP_WORKSPACE is the opp_env workspace that holds it
# (default: $HOME/default_workspace). Writes fanet_validation/results/<plan>.vec,
# its CSV export <plan>_vectors.csv and fanet_validation/logs/<plan>.log.
# Same commands as the authors' wsl_run_plan.sh, with the folder found
# relative to this script instead of a fixed home directory.
set -u
PLAN="$1"; LIMIT="${2:-}"; FOLDER="${3:-fanet_validation}"
FV="$(cd "$(dirname "${BASH_SOURCE[0]}")/$FOLDER" && pwd)"
WSP="${OPP_WORKSPACE:-$HOME/default_workspace}"
EXTRA=""; [ -n "$LIMIT" ] && EXTRA="--sim-time-limit=$LIMIT"
cd "$WSP" || { echo "opp_env workspace not found: $WSP"; exit 1; }
opp_env run inet-4.7.0 -c "cd '$FV' && mkdir -p results logs && \
  opp_run -m -u Cmdenv -c $PLAN -n .:\$INET_ROOT/src -l \$INET_ROOT/src/INET \
    --cmdenv-express-mode=true $EXTRA omnetpp.ini > logs/$PLAN.log 2>&1; \
  rc=\$?; echo rc=\$rc >> logs/$PLAN.log; \
  if [ -f results/$PLAN.vec ]; then opp_scavetool export -F CSV-R \
    -o results/${PLAN}_vectors.csv results/$PLAN.vec >> logs/$PLAN.log 2>&1; fi; true" \
  > /dev/null 2>&1
echo "plan=$PLAN $(grep '^rc=' "$FV/logs/$PLAN.log" | tail -1)"
grep -E 'Error|<!>' "$FV/logs/$PLAN.log" | head -5
ls -la "$FV/results/${PLAN}_vectors.csv" 2>/dev/null | awk '{print "csv", $5, "bytes"}'
