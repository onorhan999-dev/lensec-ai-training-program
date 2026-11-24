
from pathlib import Path
import xml.etree.ElementTree as ET

from annolab.formats import (
    load_voc_annotations,
    calculate_dataset_statistics,
    save_statistics,
    validate_boxes,
    save_validation_issues,
    image_size,
)

dataset_dir = Path(r"C:\Lensec_Datasets\VOCdevkit\VOC2012")
annotations_dir = dataset_dir / "Annotations"
images_dir = dataset_dir / "JPEGImages"
output_dir = Path("output/VOC2012")

xml_files = sorted(annotations_dir.glob("*.xml"))
image_files = sorted(images_dir.glob("*.jpg"))

if not xml_files or not image_files:
    raise FileNotFoundError("VOC2012 dataset not found")

class_names = sorted({
    obj.findtext("name")
    for xml_path in xml_files
    for obj in ET.parse(xml_path).getroot().findall("object")
    if obj.findtext("name")
})

all_boxes = []
issues = []

print("Processing VOC2012...")

for xml_path in xml_files:
    boxes = load_voc_annotations(xml_path, class_names)
    all_boxes.extend(boxes)

    image_path = images_dir / (xml_path.stem + ".jpg")

    if not image_path.exists():
        issues.append({
            "file": str(xml_path),
            "box": "",
            "reason": "Label without image"
        })
        continue

    if not boxes:
        issues.append({
            "file": str(xml_path),
            "box": "",
            "reason": "Empty annotation"
        })

    width, height = image_size(image_path)

    issues.extend(
        validate_boxes(
            boxes,
            width,
            height,
            num_classes=len(class_names)
        )
    )

for image_path in image_files:
    if not (annotations_dir / (image_path.stem + ".xml")).exists():
        issues.append({
            "file": str(image_path),
            "box": "",
            "reason": "Image without label"
        })

image_names = [p.name for p in image_files]

stats = calculate_dataset_statistics(all_boxes, image_names)

(output_dir / "statistics").mkdir(parents=True, exist_ok=True)
(output_dir / "validation").mkdir(parents=True, exist_ok=True)

save_statistics(stats, output_dir / "statistics")

save_validation_issues(
    issues,
    output_dir / "validation" / "validation_issues.csv"
)

print("Total images:", len(image_files))
print("Total XML files:", len(xml_files))
print("Total boxes:", len(all_boxes))
print("Total classes:", len(class_names))
print("Validation issues:", len(issues))
print("Reports saved successfully!")
