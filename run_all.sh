#!/bin/zsh
# Runs the three sequence lengths in parallel with a hard 30-minute limit, then builds the result tables.
cd "$(dirname "$0")"
PY=${PY:-python}
LIMIT=${LIMIT:-1800}
TARGET=${TARGET:-level}; export TARGET
O=outputs; [ "$TARGET" != level ] && O=outputs/$TARGET
mkdir -p $O/logs
$PY -u run_experiment.py --seq-len 12 --threads 1 > $O/logs/L12.log 2>&1 & p1=$!
$PY -u run_experiment.py --seq-len 24 --threads 2 > $O/logs/L24.log 2>&1 & p2=$!
$PY -u run_experiment.py --seq-len 36 --threads 2 > $O/logs/L36.log 2>&1 & p3=$!
( sleep $LIMIT; echo "time limit reached, stopping"; kill $p1 $p2 $p3 2>/dev/null ) & guard=$!
wait $p1 $p2 $p3
kill $guard 2>/dev/null
$PY summarize.py > $O/summary.txt 2>&1
echo "done"; tail -n 3 $O/logs/*.log
