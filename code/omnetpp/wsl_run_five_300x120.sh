#!/usr/bin/env bash
# Run the five plans of fanet_validation_300x120 in OMNeT++ 6.4.0 + INET 4.7.0
# (WSL, opp_env), inside ONE opp_env session, the five simulations in
# parallel. Same opp_run and opp_scavetool commands as wsl_run_plan.sh, with
# each plan's full sim-time-limit from plans.ini.
#   bash wsl_run_five_300x120.sh            (folder: ~/fanet_validation_300x120)
# The plan names are expanded here, before opp_env: opp_env embeds the
# command in a nix expression, where "${...}" would be interpreted.
set -u
FV="${1:-$HOME/fanet_validation_300x120}"
export PATH="$HOME/.venv/bin:$HOME/.nix-profile/bin:$PATH"
cd "$HOME/default_workspace" || exit 1
rm -f "$FV/ALLDONE"
# ";" (not "&&") so that cd and mkdir run in the shell before the background jobs
CMD="cd '$FV' || exit 1; mkdir -p results logs; "
for P in s1000_A s1001_A s1002_A s1000_B s1001_C; do
  CMD+="( opp_run -m -u Cmdenv -c $P -n .:\$INET_ROOT/src -l \$INET_ROOT/src/INET"
  CMD+=" --cmdenv-express-mode=true omnetpp.ini > logs/$P.log 2>&1;"
  CMD+=" echo rc=\$? >> logs/$P.log;"
  CMD+=" opp_scavetool export -F CSV-R -o results/${P}_vectors.csv results/$P.vec >> logs/$P.log 2>&1 ) & "
done
CMD+="wait"
date +%s > "$FV/run_start.txt"
opp_env run inet-4.7.0 -c "$CMD" > "$FV/opp_env_session.log" 2>&1
date +%s > "$FV/run_end.txt"
echo ALLDONE > "$FV/ALLDONE"
