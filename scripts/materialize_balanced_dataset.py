"""Create a training list that preserves the clean v4 pool and upweights crowd data."""

from __future__ import annotations

import json
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE / "datasets" / "merged_mask_final_v2"
OUTPUT = WORKSPACE / "datasets" / "merged_mask_final_v3"
REPEAT_UNIFIED = 4


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_train = read_lines(SOURCE / "splits" / "train.txt")
    merge_summary = json.loads(
        (WORKSPACE / "datasets" / "merged_mask_final_v1" / "merge_summary.json").read_text(encoding="utf-8")
    )
    v4_count = int(merge_summary["stats"]["v4_images"])
    unified_count = int(merge_summary["stats"]["unified_images"])
    if len(source_train) != v4_count + unified_count:
        raise ValueError("merged training list does not match the recorded source counts")

    v4_images = source_train[:v4_count]
    unified_images = source_train[v4_count:]
    train_images = v4_images + unified_images * REPEAT_UNIFIED
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "splits").mkdir()
    (OUTPUT / "splits" / "train.txt").write_text("\n".join(train_images) + "\n", encoding="utf-8")
    for split in ("val_v4", "test_v4", "val_unified", "test_naj"):
        source = SOURCE / "splits" / f"{split}.txt"
        (OUTPUT / "splits" / f"{split}.txt").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (OUTPUT / "dataset.yaml").write_text(
        f"path: {OUTPUT.as_posix()}\n"
        "train: splits/train.txt\n"
        "val: splits/val_v4.txt\n"
        "test: splits/test_v4.txt\n"
        "names:\n"
        "  0: with_mask\n"
        "  1: without_mask\n"
        "  2: mask_weared_incorrect\n",
        encoding="utf-8",
    )
    summary = {
        "source_dataset": str(SOURCE),
        "output": str(OUTPUT),
        "v4_unique_images": v4_count,
        "unified_unique_images": unified_count,
        "unified_repeat_factor": REPEAT_UNIFIED,
        "train_list_images": len(train_images),
        "validation_lists_reused": ["val_v4", "test_v4", "val_unified", "test_naj"],
    }
    (OUTPUT / "balance_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
