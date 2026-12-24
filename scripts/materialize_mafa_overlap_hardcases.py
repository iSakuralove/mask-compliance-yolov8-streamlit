"""Extract manually re-annotated MAFA overlap cases into the project label contract."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps


WORKSPACE = Path(__file__).resolve().parents[1]
ANNOTATION_CSV = Path(r"F:\YOLO数据集\datasets\AnnotationMAFA\train_mafa_annotation.csv")
ARCHIVE = Path(r"F:\YOLO数据集\datasets\datasets\mafa\mafa-data.zip")
OUTPUT = WORKSPACE / "datasets" / "mafa_overlap_hardcases"
MAX_SIDE = 1280

# AnnotationMAFA uses 0=unmasked, 1=masked, 2=incorrectly masked,
# 3=overlap with another object. The project contract maps object overlap to
# without_mask because the covering object is not a protective face mask.
CLASS_MAP = {
    0: 1,
    1: 0,
    2: 2,
    3: 1,
}


def read_annotations() -> dict[str, list[tuple[int, float, float, float, float]]]:
    grouped: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with ANNOTATION_CSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["name_file"]].append(
                (
                    int(row["label"]),
                    float(row["x"]),
                    float(row["y"]),
                    float(row["w"]),
                    float(row["h"]),
                )
            )
    return dict(grouped)


def yolo_line(
    original_label: int,
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> str | None:
    left = max(0.0, min(float(image_width), x))
    top = max(0.0, min(float(image_height), y))
    right = max(left, min(float(image_width), x + width))
    bottom = max(top, min(float(image_height), y + height))
    box_width = right - left
    box_height = bottom - top
    if box_width <= 1.0 or box_height <= 1.0:
        return None
    class_id = CLASS_MAP[original_label]
    center_x = (left + right) / 2.0 / image_width
    center_y = (top + bottom) / 2.0 / image_height
    normalized_width = box_width / image_width
    normalized_height = box_height / image_height
    return (
        f"{class_id} {center_x:.8f} {center_y:.8f} "
        f"{normalized_width:.8f} {normalized_height:.8f}"
    )


def main() -> None:
    for path in (ANNOTATION_CSV, ARCHIVE):
        if not path.is_file():
            raise FileNotFoundError(path)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

    annotations = read_annotations()
    selected = {
        name
        for name, boxes in annotations.items()
        if any(original_label == 3 for original_label, *_ in boxes)
    }
    if not selected:
        raise RuntimeError("No MAFA overlap cases found")

    image_dir = OUTPUT / "images" / "train"
    label_dir = OUTPUT / "labels" / "train"
    split_dir = OUTPUT / "splits"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    image_paths: list[str] = []
    original_counts: Counter[int] = Counter()
    mapped_counts: Counter[int] = Counter()
    skipped_boxes = 0

    with zipfile.ZipFile(ARCHIVE) as archive:
        for index, name in enumerate(sorted(selected)):
            entry_name = f"train-images/images/{name}"
            with archive.open(entry_name) as entry:
                source_bytes = entry.read()
            with Image.open(io.BytesIO(source_bytes)) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
                image_width, image_height = image.size
                if max(image_width, image_height) > MAX_SIDE:
                    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                output_stem = f"mafa_overlap_{index:06d}"
                output_image = image_dir / f"{output_stem}.jpg"
                output_label = label_dir / f"{output_stem}.txt"
                image.save(output_image, format="JPEG", quality=95, optimize=True)

            lines: list[str] = []
            for original_label, x, y, width, height in annotations[name]:
                original_counts[original_label] += 1
                line = yolo_line(
                    original_label,
                    x,
                    y,
                    width,
                    height,
                    image_width,
                    image_height,
                )
                if line is None:
                    skipped_boxes += 1
                    continue
                mapped_counts[CLASS_MAP[original_label]] += 1
                lines.append(line)
            if not lines:
                raise RuntimeError(f"No valid boxes for {name}")
            output_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            image_paths.append(str(output_image))

    (split_dir / "train.txt").write_text("\n".join(image_paths) + "\n", encoding="utf-8")
    (OUTPUT / "dataset.yaml").write_text(
        f"path: {OUTPUT.as_posix()}\n"
        "train: splits/train.txt\n"
        "names:\n"
        "  0: with_mask\n"
        "  1: without_mask\n"
        "  2: mask_weared_incorrect\n",
        encoding="utf-8",
    )
    summary = {
        "source_annotation": str(ANNOTATION_CSV),
        "source_archive": str(ARCHIVE),
        "selected_images": len(image_paths),
        "selected_for_overlap": len(selected),
        "original_box_counts": {str(key): value for key, value in sorted(original_counts.items())},
        "mapped_box_counts": {str(key): value for key, value in sorted(mapped_counts.items())},
        "skipped_invalid_boxes": skipped_boxes,
        "class_map": {str(key): value for key, value in CLASS_MAP.items()},
    }
    (OUTPUT / "materialize_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
