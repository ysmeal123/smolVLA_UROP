"""Merge battery + bomb skill-2 datasets into a single dataset.

Usage:
    python merge_skill2_datasets.py                                   # merge ALL episodes from both
    python merge_skill2_datasets.py --battery-n 60 --bomb-n 60        # take only first 60 from each
    python merge_skill2_datasets.py --push                            # also push merged dataset to Hub
    python merge_skill2_datasets.py --output kmg0620/custom_id        # override merged repo_id

Sources (defaults):
    kmg0620/skill2_hazard_removal   ("Remove the battery")
    kmg0620/bomb_hazard_removal     ("Remove the bomb")

Result:
    kmg0620/skill2_hazard_merged    (task_index 0 = battery, 1 = bomb — auto-assigned)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import aggregate_datasets, split_dataset
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


DEFAULT_BATTERY_REPO = "kmg0620/skill2_hazard_removal"
DEFAULT_BOMB_REPO = "kmg0620/bomb_hazard_removal"
DEFAULT_OUTPUT_REPO = "kmg0620/skill2_hazard_merged"


def _load_or_die(repo_id: str) -> LeRobotDataset:
    root = HF_LEROBOT_HOME / repo_id
    if not (root / "meta" / "info.json").exists():
        sys.exit(f"❌ Dataset not found locally: {root}\n   Record episodes first or pull from the Hub.")
    ds = LeRobotDataset(repo_id=repo_id)
    print(f"📂 Loaded {repo_id}: {ds.num_episodes} episodes, {ds.num_frames} frames")
    return ds


def _take_n(ds: LeRobotDataset, n: int, label: str, from_end: bool = False) -> tuple[LeRobotDataset, "Path | None"]:
    """Return a temporary subset dataset of n episodes (first n by default,
    or last n if from_end=True). Returns (ds, tmp_root_to_cleanup).

    split_dataset uses the dict keys as subset folder names (created under
    output_dir), so we use a unique key per call to avoid collisions when
    slicing multiple sources in one run.
    """
    if n >= ds.num_episodes:
        if n > ds.num_episodes:
            print(f"⚠️  Requested {n} {label} episodes but only {ds.num_episodes} exist — using all.")
        return ds, None

    if from_end:
        indices = list(range(ds.num_episodes - n, ds.num_episodes))
        slice_tag = f"last{n}"
    else:
        indices = list(range(n))
        slice_tag = f"first{n}"

    # Unique subset folder name per (label, slice_tag). Lives under a shared
    # "_tmp_merge" parent so all temp slices land in one place we can clean up.
    output_parent = HF_LEROBOT_HOME / "_tmp_merge"
    subset_name = f"{label}_{slice_tag}"
    tmp_root = output_parent / subset_name
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    output_parent.mkdir(parents=True, exist_ok=True)

    print(f"✂️  Slicing {label}: {slice_tag} of {ds.num_episodes} (eps {indices[0]}–{indices[-1]}) → {tmp_root}")
    subsets = split_dataset(ds, {subset_name: indices}, output_dir=output_parent)
    return subsets[subset_name], tmp_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--battery", default=DEFAULT_BATTERY_REPO, help=f"Battery dataset repo (default: {DEFAULT_BATTERY_REPO})")
    parser.add_argument("--bomb", default=DEFAULT_BOMB_REPO, help=f"Bomb dataset repo (default: {DEFAULT_BOMB_REPO})")
    parser.add_argument("--battery-n", type=int, default=None, help="Use only N battery episodes (default: all)")
    parser.add_argument("--bomb-n", type=int, default=None, help="Use only N bomb episodes (default: all)")
    parser.add_argument("--from-end", action="store_true",
                        help="Take last N episodes instead of first N (applies to both --battery-n and --bomb-n)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_REPO, help=f"Merged dataset repo_id (default: {DEFAULT_OUTPUT_REPO})")
    parser.add_argument("--push", action="store_true", help="Push the merged dataset to the Hugging Face Hub")
    parser.add_argument("--overwrite", action="store_true", help="Delete an existing local merged dataset before merging")
    args = parser.parse_args()

    battery = _load_or_die(args.battery)
    bomb = _load_or_die(args.bomb)

    output_root = HF_LEROBOT_HOME / args.output
    if output_root.exists():
        if not args.overwrite:
            sys.exit(f"❌ Output dataset already exists at {output_root}. Pass --overwrite to replace it.")
        print(f"🗑️  Removing existing {output_root}")
        shutil.rmtree(output_root)

    tmp_roots = []
    if args.battery_n is not None:
        battery, tmp = _take_n(battery, args.battery_n, "battery", from_end=args.from_end)
        if tmp: tmp_roots.append(tmp)
    if args.bomb_n is not None:
        bomb, tmp = _take_n(bomb, args.bomb_n, "bomb", from_end=args.from_end)
        if tmp: tmp_roots.append(tmp)

    try:
        print(f"\n🔀 Merging into {args.output}  (battery={battery.num_episodes}ep, bomb={bomb.num_episodes}ep)")
        # NOTE: video_files_size_in_mb is set very small (1 MB) so each source
        # video file gets copied to its own destination file. The default
        # behavior concatenates videos into a shared dst file via stream-copy,
        # which fails on H.264 streams whose DTS values collide between
        # episodes. One-file-per-source sidesteps that entirely.
        aggregate_datasets(
            repo_ids=[battery.repo_id, bomb.repo_id],
            aggr_repo_id=args.output,
            roots=[Path(battery.root), Path(bomb.root)],
            aggr_root=output_root,
            video_files_size_in_mb=1,
        )
        merged = LeRobotDataset(repo_id=args.output, root=str(output_root))
        print(f"✅ Merged dataset: {merged.num_episodes} episodes, {merged.num_frames} frames at {output_root}")

        if args.push:
            print(f"\n🚀 Pushing {args.output} to Hugging Face Hub...")
            merged.push_to_hub(tags=["TeLeRobot", "skill2", "hazard-removal"])
            print(f"✅ Pushed {args.output}.")
        else:
            print("(skipping push — pass --push to upload)")
    finally:
        for tmp in tmp_roots:
            if tmp.exists():
                print(f"🧹 Cleaning up temp dataset: {tmp}")
                shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
