"""Add manually re-annotated MAFA overlap cases to the balanced training list."""

from __future__ import annotations

import json
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE / "datasets" / "merged_mask_final_v3"
OVERLAP = WORKSPACE / "datasets" / "mafa_overlap_hardcases"
OUTPUT = WORKSPACE / "datasets" / "merged_mask_final_v4"
REPEAT_OVERLAP = 2


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_train = read_lines(SOURCE / "splits" / "train.txt")
    overlap_train = read_lines(OVERLAP / "splits" / "train.txt")
    if not source_train or not overlap_train:
        raise ValueError("Both source and overlap training lists must contain images")

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "splits").mkdir()
    train_images = source_train + overlap_train * REPEAT_OVERLAP
    (OUTPUT / "splits" / "train.txt").write_text("\n".join(train_images) + "\n", encoding="utf-8")
    for split in ("val_v4", "test_v4", "val_unified", "test_naj"):
        source = SOURCE / "splits" / f"{split}.txt"
        (OUTPUT / "splits" / f"{split}.txt").write_text(
            source.read_text(encoding="utf-8"), encoding="utf-8"
        )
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
        "overlap_dataset": str(OVERLAP),
        "output": str(OUTPUT),
        "source_train_images": len(source_train),
        "overlap_images": len(overlap_train),
        "overlap_repeat_factor": REPEAT_OVERLAP,
        "train_list_images": len(train_images),
        "validation_lists_reused": ["val_v4", "test_v4", "val_unified", "test_naj"],
    }
    (OUTPUT / "balance_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
