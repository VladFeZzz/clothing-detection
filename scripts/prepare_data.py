import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
PROCESSED_ROOT = ROOT / "data" / "processed"
SPLITS = ("train", "valid", "test")
CLASS_MAP = {0: 0, 1: 2, 2: 3, 3: 5, 4: 1, 5: 6, 6: 4, 7: 1, 8: 1}
CLASS_NAMES = ["bag", "bottom", "dress", "hat", "shoes", "outer", "top"]
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def prepare_split(split: str, totals: Counter[int]) -> None:
    source = RAW_ROOT / split
    source_images = source / "images"
    source_labels = source / "labels"
    target_images = PROCESSED_ROOT / split / "images"
    target_labels = PROCESSED_ROOT / split / "labels"

    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ in {source}")

    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    images = {
        path.stem: path
        for path in source_images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    labels = {path.stem: path for path in source_labels.glob("*.txt")}

    missing_labels = sorted(images.keys() - labels.keys())
    orphan_labels = sorted(labels.keys() - images.keys())
    if missing_labels or orphan_labels:
        raise ValueError(
            f"Image/label mismatch in {split}: "
            f"{len(missing_labels)} missing labels, {len(orphan_labels)} orphan labels"
        )

    for stem, image_path in sorted(images.items()):
        label_path = labels[stem]
        kept_rows = []
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if len(fields) < 5:
                raise ValueError(f"Malformed annotation at {label_path}:{line_number}")
            try:
                class_id = int(fields[0])
            except ValueError as error:
                raise ValueError(
                    f"Invalid class ID at {label_path}:{line_number}: {fields[0]}"
                ) from error

            if class_id == 9:
                continue
            if class_id not in CLASS_MAP:
                raise ValueError(
                    f"Unsupported class ID at {label_path}:{line_number}: {class_id}"
                )

            fields[0] = str(CLASS_MAP[class_id])
            kept_rows.append(" ".join(fields))
            totals[CLASS_MAP[class_id]] += 1

        target_image = target_images / image_path.name
        target_label = target_labels / label_path.name
        if not kept_rows:
            target_image.unlink(missing_ok=True)
            target_label.unlink(missing_ok=True)
            continue

        shutil.copy2(image_path, target_image)
        target_label.write_text("\n".join(kept_rows) + "\n", encoding="utf-8")


def write_dataset_yaml() -> None:
    yaml_path = PROCESSED_ROOT / "data.yaml"
    names = ", ".join(f"'{name}'" for name in CLASS_NAMES)
    yaml_path.write_text(
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: [{names}]\n",
        encoding="utf-8",
    )


def main() -> None:
    totals: Counter[int] = Counter()
    for split in SPLITS:
        prepare_split(split, totals)
    write_dataset_yaml()

    print("Кількість об'єктів у підготовленому датасеті:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name}: {totals[class_id]}")


if __name__ == "__main__":
    main()
