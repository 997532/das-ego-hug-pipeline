#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE="${1:-$ROOT/github_release}"

if [[ "$RELEASE" == "$ROOT" ]]; then
  echo "Refusing to use the source project as the release directory." >&2
  exit 2
fi
if [[ -e "$RELEASE" ]] && [[ -n "$(find "$RELEASE" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Release directory is not empty: $RELEASE" >&2
  echo "Move or remove it explicitly, then run this script again." >&2
  exit 2
fi

mkdir -p "$RELEASE"

copy_file() {
  local rel="$1"
  if [[ ! -f "$ROOT/$rel" ]]; then
    echo "Missing required release file: $rel" >&2
    exit 2
  fi
  mkdir -p "$RELEASE/$(dirname "$rel")"
  cp -a "$ROOT/$rel" "$RELEASE/$rel"
}

copy_tree() {
  local rel="$1"
  if [[ ! -d "$ROOT/$rel" ]]; then
    echo "Missing required release directory: $rel" >&2
    exit 2
  fi
  mkdir -p "$RELEASE/$rel"
  rsync -a \
    --exclude='__pycache__/' \
    --exclude='*.py[cod]' \
    --exclude='*.before_*' \
    "$ROOT/$rel/" "$RELEASE/$rel/"
}

root_files=(
  .github/workflows/ci.yml
  .gitattributes
  .gitignore
  .pre-commit-config.yaml
  CONTRIBUTING.md
  LICENSE
  Makefile
  README.md
  THIRD_PARTY_NOTICES.md
  environment.yaml
  prepare_github_release.sh
  pyproject.toml
)
for rel in "${root_files[@]}"; do
  copy_file "$rel"
done

copy_tree src
copy_tree tests

tool_files=(
  _common.py
  align_mano_multijoint_depth.py
  annotate_object_masks.py
  annotate_object_masks_sam3.py
  annotate_object_masks_sam3_video.py
  build_final_annotations.py
  build_official_camera2_pose_candidates.py
  convert_metric_fit_for_hug.py
  das_ego_record_episode.py
  das_ego_rectify_stereo_matlab_equiv.py
  das_ego_s2m2_depth.py
  das_ego_to_hug.py
  event_config.py
  extract_event_frames.py
  propagate_grasp_to_nohand.py
  run_event_pipeline.py
  run_hamer_candidates.py
  validate_hug_dataset_visuals.py
  validate_pose_propagation.py
)
for name in "${tool_files[@]}"; do
  copy_file "tools/$name"
done

config_files=(
  configs/events/event.example.yaml
  configs/reviews/propagation_visual_review.example.json
  configs/reviews/static_validation_review.example.json
  configs/train.yaml
  configs/train_event_overfit.example.yaml
  configs/train_event_smoke.example.yaml
)
for rel in "${config_files[@]}"; do
  copy_file "$rel"
done

copy_file docs/mcap_to_hug_pkl_updated.md
copy_file rawdata/init.sh
copy_file rawdata/run.sh

# Small project assets that are already part of the source repository. The
# restricted MANO model itself (assets/mano/models/*.pkl) is never copied.
copy_file assets/mano_rhand_mesh_faces.npy
copy_file assets/mano_rhand_shape.npy
copy_file assets/norm_stats.json

mkdir -p "$RELEASE/rawdata/data"
touch "$RELEASE/rawdata/data/.gitkeep"

chmod +x "$RELEASE/prepare_github_release.sh"
chmod +x "$RELEASE/rawdata/init.sh" "$RELEASE/rawdata/run.sh"

echo "Release folder created: $RELEASE"
echo
echo "Excluded by design:"
echo "  raw MCAP / RGB / depth / event artifacts"
echo "  outputs and training checkpoints"
echo "  SAM 3, HaMeR, S2M2, and MANO model files"
echo "  local caches and backup files"
echo "  tools/inspect_das_ego_pose_official.py (legacy inspection helper)"
echo "  tools/das_ego_annotations.example.json (legacy annotation format)"
echo
echo "Files larger than 50 MiB:"
find "$RELEASE" -type f -size +50M -printf '%s\t%p\n' \
  | sort -nr \
  | numfmt --field=1 --to=iec || true
echo
du -sh "$RELEASE"
