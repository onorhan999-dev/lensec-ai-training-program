
import json
from pathlib import Path
from collections import defaultdict

from annolab.formats import (
    load_coco_annotations,
    calculate_dataset_statistics,
    save_statistics,
    validate_boxes,
    save_validation_issues,
    image_size,
)

annotation_path = Path(
    r"C:\Lensec_Datasets\annotations\instances_val2017.json"
)

images_dir = Path("task1_data/val2017")
output_dir = Path("output/COCO_val2017")

print("Processing full COCO val2017...")

with open(annotation_path, "r", encoding="utf-8") as file:
    data = json.load(file)

images = data["images"]
categories = data["categories"]

all_boxes = load_coco_annotations(annotation_path)

image_names = [img["file_name"] for img in images]

boxes_by_image = defaultdict(list)

for box in all_boxes:
    boxes_by_image[box.image_name].append(box)

issues = []

for img in images:
    image_name = img["file_name"]
    image_path = images_dir / image_name

    if not image_path.exists():
        issues.append({
            "file": image_name,
            "box": "",
            "reason": "Annotation without image"
        })
        continue

    try:
        width, height = image_size(image_path)

        if width != img["width"] or height != img["height"]:
            issues.append({
                "file": image_name,
                "box": "",
                "reason": "Image dimensions mismatch"
            })

        issues.extend(
            validate_boxes(
                boxes_by_image[image_name],
                width,
                height,
                num_classes=len(categories)
            )
        )

    except (ValueError, OSError) as error:
        issues.append({
            "file": image_name,
            "box": "",
            "reason": str(error)
        })

known_images = set(image_names)

for image_path in images_dir.glob("*.jpg"):
    if image_path.name not in known_images:
        issues.append({
            "file": image_path.name,
            "box": "",
            "reason": "Image missing from COCO JSON"
        })

stats = calculate_dataset_statistics(
    all_boxes,
    image_names
)

(output_dir / "statistics").mkdir(
    parents=True, exist_ok=True
)

(output_dir / "validation").mkdir(
    parents=True, exist_ok=True
)

save_statistics(
    stats,
    output_dir / "statistics"
)

save_validation_issues(
    issues,
    output_dir / "validation" / "validation_issues.csv"
)

print("Total images:", len(images))
print("Total annotations:", len(data["annotations"]))
print("Total boxes:", len(all_boxes))
print("Total classes:", len(categories))
print("Validation issues:", len(issues))
print("Reports saved successfully!")
