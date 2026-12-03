#!/bin/bash
# Speed A/B of two Quarry builds on the served model with the real cache size.
# Stops quarry.service while it runs (the model needs the RAM) and starts it again at the end.
#   research/ab_bench.sh OLD_BINARY NEW_BINARY [runs per build, default 2]
# Results: ~/.local/state/quarry/ab/<time>/summary.txt
set -u
OLD=${1:?old binary}; NEW=${2:?new binary}; RUNS=${3:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=$(sed -n 's/^QUARRY_MODEL=//p' ~/.config/quarry/quarry.env | tail -1)
CACHE=${CACHE:-5.8}
OUT=~/.local/state/quarry/ab/$(date +%Y%m%d-%H%M); mkdir -p "$OUT"
cp "$OLD" "$OUT/quarry-old"; cp "$NEW" "$OUT/quarry-new"
systemctl --user stop quarry.service
trap 'systemctl --user start quarry.service' EXIT
for i in $(seq "$RUNS"); do
  for b in old new; do
    systemd-run --user --wait --collect -q -p MemoryMax=9500M -p MemorySwapMax=0 \
      -E QUARRY_CACHE_GB="$CACHE" -E QUARRY_STATS=1 -E QUARRY_MMPROJ=none -E QUARRY_PREFIX_DIR= \
      bash -c "'$OUT/quarry-$b' run -m '$MODEL' -f '$HERE/ab_prompt.txt' -n 256 --temp 0 -c 8192 > '$OUT/$b.$i.out' 2> '$OUT/$b.$i.err'"
    echo "$b run $i: $(grep -E 'prompt tokens' "$OUT/$b.$i.err" | tail -1)" | tee -a "$OUT/summary.txt"
    grep -E 'experts:' "$OUT/$b.$i.err" | tail -1 | cut -c1-400 >> "$OUT/summary.txt"
  done
done
echo "results: $OUT/summary.txt"
