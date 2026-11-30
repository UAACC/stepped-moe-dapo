#!/bin/bash
# Make a Stepped-MoE checkpoint directory from a token-routed one WITHOUT copying weights:
# every file is a symlink except config.json, which gets the `segment_routing` field that the
# reference install_routing writes (reference/segment_routing.py:172-174) and that the DAPO loader
# (smoe/verl_ext.py) reads (docs/1-design.md §1.5). Needs only bash and jq.
# Usage: make_segment_ckpt.sh <src_dir> <dst_dir> <segment_length> [num_experts=8] [exempt_layers=0] [mixture_weights=token]
set -euo pipefail
src=$(readlink -f "$1"); dst=$2; S=$3; K=${4:-8}; EX=${5:-0}; MW=${6:-token}
[[ -e $dst ]] && { echo "exists: $dst"; exit 1; }
mkdir -p "$dst"
for f in "$src"/* "$src"/.revision; do
  [[ -e $f ]] || continue
  b=$(basename "$f"); [[ $b == config.json ]] && continue
  ln -s "$f" "$dst/$b"
done
jq --argjson S "$S" --argjson K "$K" --argjson EX "$EX" --arg MW "$MW" \
  '. + {segment_routing: {mode: "segment", segment_length: $S, num_experts: $K, trainable: "full", mixture_weights: $MW, exempt_layers: $EX}}' \
  "$src/config.json" > "$dst/config.json"
echo "$dst <- $src  segment_routing: $(jq -c .segment_routing "$dst/config.json")"
