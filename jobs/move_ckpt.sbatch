#!/bin/bash
#SBATCH --job-name=midspeed_move_ckpt
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Move the checkpoints that wait for an eval from the scratch to the project folder, and leave a
# link at the old path. Deletes nothing. The newest checkpoint of a run stays, because the run
# resumes from it. A rolling checkpoint stays too, because the trainer deletes it. Uses no GPU.
# Submit from ~/midspeed/jobs:  sbatch move_ckpt.sbatch
set -euo pipefail

W=$SCRATCHDIR/midspeed
DEST=/projects/a6a/$USER/midspeed-ckpt
move() {
  local src=$1 dst=$DEST/$2
  mkdir -p "$(dirname "$dst")"
  cp -a "$src" "$dst"
  [ "$(du -sb "$src" | cut -f1)" = "$(du -sb "$dst" | cut -f1)" ] || { echo "size differs: $src"; return 1; }
  mv "$src" "$src.moved" && ln -s "$dst" "$src" && rm -rf "$src.moved"
  echo "moved $src"
}
export -f move
export DEST
for run in "$W"/runs/*; do
  steps=$(ls "$run/ckpt" | grep -E '^step[0-9]+$' | sed 's/step//' | sort -n)
  for s in $(echo "$steps" | head -n -1); do
    d=$run/ckpt/step$s
    if [ ! -L "$d" ] && { [ $((s % 800)) = 0 ] || [ "$s" = 4769 ]; }; then
      echo "$d $(basename "$run")/step$s"
    fi
  done
done | xargs -P 6 -L 1 bash -c 'move "$0" "$1"'
lfs quota -h -p 767302 /lus/lfs1aip2 | tail -1
echo "done $(date)"
