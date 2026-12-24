"""Materialize the merged dataset with bounded image dimensions for training."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE_DATASET = WORKSPACE / "datasets" / "merged_mask_final_v1"
OUTPUT = WORKSPACE / "datasets" / "merged_mask_final_v2"
MAX_SIDE = 1280


def label_for(image: Path) -> Path:
    parts = list(image.parts)
    index = next(i for i, part in enumerate(parts) if part.lower() == "images")
    parts[index] = "labels"
    label = Path(*parts).with_suffix(".txt")
    if not label.is_file():
        raise FileNotFoundError(label)
    return label


def materialize_split(name: str, source_list: Path) -> dict[str, int]:
    source_images = [
        Path(line.strip())
        for line in source_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    image_dir = OUTPUT / "images" / name
    label_dir = OUTPUT / "labels" / name
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[str] = []
    resized = 0
    linked = 0

    for index, source_image in enumerate(source_images):
        source_label = label_for(source_image)
        suffix = source_image.suffix.lower()
        stem = f"{index:06d}_{source_image.stem}"
        output_image = image_dir / f"{stem}{suffix}"
        output_label = label_dir / f"{stem}.txt"

        with Image.open(source_image) as image:
            width, height = image.size
            needs_resize = max(width, height) > MAX_SIDE
            if needs_resize:
                image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                image.save(output_image, quality=95, optimize=True)
                resized += 1
            else:
                try:
                    os.link(source_image, output_image)
                except OSError:
                    shutil.copy2(source_image, output_image)
                linked += 1

        shutil.copy2(source_label, output_label)
        output_paths.append(str(output_image))

    (OUTPUT / "splits" / f"{name}.txt").parent.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "splits" / f"{name}.txt").write_text(
        "\n".join(output_paths) + "\n", encoding="utf-8"
    )
    return {"images": len(source_images), "resized": resized, "linked": linked}


def write_yaml(name: str, train: str, val: str, test: str | None = None) -> None:
    text = (
        f"path: {OUTPUT.as_posix()}\n"
        f"train: splits/{train}.txt\n"
        f"val: splits/{val}.txt\n"
    )
    if test is not None:
        text += f"test: splits/{test}.txt\n"
    text += "names:\n  0: with_mask\n  1: without_mask\n  2: mask_weared_incorrect\n"
    (OUTPUT / name).write_text(text, encoding="utf-8")


def main() -> None:
    if not SOURCE_DATASET.is_dir():
        raise FileNotFoundError(SOURCE_DATASET)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

    OUTPUT.mkdir(parents=True)
    summary = {
        "max_side": MAX_SIDE,
        "splits": {},
    }
    for split in ("train", "val_v4", "test_v4", "val_unified", "test_naj"):
        source_list = SOURCE_DATASET / "splits" / f"{split}.txt"
        summary["splits"][split] = materialize_split(split, source_list)

    write_yaml("dataset.yaml", "train", "val_v4", "test_v4")
    write_yaml("dataset_unified_holdout.yaml", "train", "val_unified")
    write_yaml("dataset_naj_holdout.yaml", "train", "test_naj")
    (OUTPUT / "materialize_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
