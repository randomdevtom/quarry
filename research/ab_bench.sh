#!/bin/bash
# Speed A/B of two Quarry builds on the served model with the real cache size.
# Stops quarry.service while it runs (the model needs the RAM) and starts it again at the end.
#   research/ab_bench.sh OLD_BINARY NEW_BINARY [runs per build, default 2]
# The new build also runs with each setting in VARIANTS (name:VAR=value, space separated);
# default: without the Q4_KR repack, with the two-layers-ahead prefetch, and with one prefetch in
# flight (keeps an I/O thread free for demand misses). VARIANTS= skips them.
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
VARIANTS=${VARIANTS-"nokr:QUARRY_NO_KR=1 ahead2:QUARRY_PF_AHEAD2=4 pf1:QUARRY_PF_INFLIGHT=1"}
for i in $(seq "$RUNS"); do
  for b in old new $(for v in $VARIANTS; do echo "${v%%:*}"; done); do
    bin=$b; extra=()
    if [ "$b" != old ] && [ "$b" != new ]; then
      bin=new
      for v in $VARIANTS; do [ "${v%%:*}" = "$b" ] && extra=(-E "${v#*:}"); done
    fi
    systemd-run --user --wait --collect -q -p MemoryMax=9500M -p MemorySwapMax=0 \
      -E QUARRY_CACHE_GB="$CACHE" -E QUARRY_STATS=1 -E QUARRY_MMPROJ=none -E QUARRY_PREFIX_DIR= "${extra[@]}" \
      bash -c "'$OUT/quarry-$bin' run -m '$MODEL' -f '$HERE/ab_prompt.txt' -n 256 --temp 0 -c 8192 > '$OUT/$b.$i.out' 2> '$OUT/$b.$i.err'"
    echo "$b run $i: $(grep -E 'prompt tokens' "$OUT/$b.$i.err" | tail -1)" | tee -a "$OUT/summary.txt"
    grep -E 'experts:' "$OUT/$b.$i.err" | tail -1 | cut -c1-400 >> "$OUT/summary.txt"
  done
done
echo "results: $OUT/summary.txt"
