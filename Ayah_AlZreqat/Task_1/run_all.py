
# ============================================================
# ANNOLAB — RUN ALL PARTS
# B1: Build the Reader
# B2: Compute Statistics
# B3: Validate Dataset
# B4: Convert Between Formats
# ============================================================

from pathlib import Path
import json
import shutil

from annolab import formats as fmt


# ============================================================
# DATASET PATHS
# ============================================================

DATA_DIR = Path("task1_data")
COCO_JSON = DATA_DIR / "dataset" / "instances_val2017_1000.json"
OUTPUT_DIR = Path("output")


# ============================================================
# B1 — BUILD THE READER
# ============================================================

def run_b1():
    print("\n========== B1: BUILD THE READER ==========")

    boxes = fmt.load_coco_annotations(COCO_JSON)

    print("Format:", fmt.detect_annotation_format(COCO_JSON))
    print("Total boxes loaded:", len(boxes))

    return boxes


# ============================================================
# B2 — COMPUTE STATISTICS
# ============================================================

def run_b2(boxes):
    print("\n========== B2: COMPUTE STATISTICS ==========")

    with open(COCO_JSON, "r", encoding="utf-8") as file:
        data = json.load(file)

    image_names = [
        image["file_name"] for image in data["images"]
    ]

    statistics = fmt.calculate_dataset_statistics(
        boxes, image_names
    )

    saved_files = fmt.save_statistics(
        statistics, OUTPUT_DIR / "B2"
    )

    print("Total images:", statistics["total_images"])
    print("Images without boxes:",
          statistics["images_with_no_boxes"])
    print("Average boxes per image:",
          statistics["average_boxes_per_image"])

    for name, path in saved_files.items():
        print(name, ":", path)


# ============================================================
# B3 — VALIDATE DATASET
# ============================================================

def run_b3(boxes):
    print("\n========== B3: VALIDATE DATASET ==========")

    with open(COCO_JSON, "r", encoding="utf-8") as file:
        data = json.load(file)

    image_sizes = {
        image["file_name"]: (
            image["width"], image["height"]
        )
        for image in data["images"]
    }

    issues = []

    # Point 1: Validate bounding boxes
    boxes_by_image = {}

    for box in boxes:
        boxes_by_image.setdefault(
            box.image_name, []
        ).append(box)

    for image_name, image_boxes in boxes_by_image.items():
        if image_name not in image_sizes:
            continue

        width, height = image_sizes[image_name]

        issues.extend(
            fmt.validate_boxes(
                image_boxes, width, height
            )
        )

    # Point 2: Check class names
    valid_class_names = {
        category["name"]
        for category in data.get("categories", [])
    }

    for box in boxes:
        if box.class_name not in valid_class_names:
            issues.append({
                "file": box.image_name,
                "box": [
                    box.x1, box.y1,
                    box.x2, box.y2
                ],
                "reason": "Class ID with no name"
            })

    # Point 2: Check image references
    image_ids = {
        image["id"] for image in data["images"]
    }

    for annotation in data.get("annotations", []):
        if annotation["image_id"] not in image_ids:
            issues.append({
                "file": str(COCO_JSON),
                "box": annotation.get("bbox", ""),
                "reason": "Annotation without image"
            })

    # Point 3: Save validation report
    report_path = fmt.save_validation_issues(
        issues,
        OUTPUT_DIR / "B3" / "validation_issues.csv"
    )

    print("Issues found:", len(issues))
    print("Report:", report_path)
    print(
        "Note: File-pair checks for YOLO/VOC are separate."
    )


# ============================================================
# B4 — CONVERT BETWEEN FORMATS
# ============================================================


def run_b4():
    print("\n========== B4: CONVERT BETWEEN FORMATS ==========")

    b4_dir = OUTPUT_DIR / "B4"
    yolo_dir = b4_dir / "yolo_labels"
    images_dir = b4_dir / "images"

    # 1. COCO -> YOLO
    fmt.coco_to_yolo(COCO_JSON, yolo_dir)
    print("COCO -> YOLO completed")

    # 2. Prepare the matching 1000 images
    images_dir.mkdir(parents=True, exist_ok=True)

    with open(COCO_JSON, "r", encoding="utf-8") as file:
        original_data = json.load(file)

    for image in original_data["images"]:
        image_name = image["file_name"]

        source = DATA_DIR / "val2017" / image_name
        destination = images_dir / image_name

        if not source.is_file():
            raise FileNotFoundError(
                f"Missing image: {source}"
            )

        if not destination.exists():
            shutil.copy2(source, destination)

    print("Matching images prepared:", len(original_data["images"]))

    # 3. YOLO -> COCO
    categories = sorted(
        original_data["categories"],
        key=lambda category: category["id"]
    )

    class_names = [
        category["name"] for category in categories
    ]

    converted_json = b4_dir / "round_trip_coco.json"

    fmt.yolo_to_coco(
        yolo_dir,
        images_dir,
        converted_json,
        class_names
    )

    print("YOLO -> COCO completed")
    print("Converted JSON:", converted_json)

    # 4. Check annotation counts
    with open(converted_json, "r", encoding="utf-8") as file:
        converted_data = json.load(file)

    original_count = len(original_data["annotations"])
    converted_count = len(converted_data["annotations"])

    print("Original annotations:", original_count)
    print("Converted annotations:", converted_count)

    if original_count == converted_count:
        print("Annotation count: PASS")
    else:
        print("Annotation count: FAIL")


    # 5. Round-trip coordinate accuracy test
    original_images = {
        image["id"]: image["file_name"]
        for image in original_data["images"]
    }

    converted_images = {
        image["id"]: image["file_name"]
        for image in converted_data["images"]
    }

    original_boxes = {}
    for ann in original_data["annotations"]:
        name = original_images[ann["image_id"]]
        original_boxes.setdefault(name, []).append(
            ann["bbox"]
        )

    converted_boxes = {}
    for ann in converted_data["annotations"]:
        name = converted_images[ann["image_id"]]
        converted_boxes.setdefault(name, []).append(
            ann["bbox"]
        )

    max_error = 0.0
    compared_boxes = 0

    for image_name, boxes in original_boxes.items():
        new_boxes = converted_boxes.get(image_name, [])

        if len(boxes) != len(new_boxes):
            raise AssertionError(
                f"Box count mismatch: {image_name}"
            )

        for original, converted in zip(boxes, new_boxes):
            error = max(
                abs(a - b)
                for a, b in zip(original, converted)
            )

            max_error = max(max_error, error)
            compared_boxes += 1

    print("Round-trip boxes compared:", compared_boxes)
    print("Maximum coordinate error:", round(max_error, 6), "pixels")

    if max_error <= 1:
        print("Round-trip accuracy: PASS")
    else:
        print("Round-trip accuracy: FAIL")

    # 6. VOC -> YOLO conversion
    print("\n--- VOC -> YOLO ---")

    voc_dir = DATA_DIR / "VOCdevkit" / "VOC2012" / "Annotations"
    voc_output = b4_dir / "voc_yolo_labels"

    voc_output.mkdir(parents=True, exist_ok=True)

    # Standard Pascal VOC class names
    voc_classes = [
        "aeroplane", "bicycle", "bird", "boat",
        "bottle", "bus", "car", "cat", "chair",
        "cow", "diningtable", "dog", "horse",
        "motorbike", "person", "pottedplant",
        "sheep", "sofa", "train", "tvmonitor"
    ]

    xml_files = sorted(voc_dir.glob("*.xml"))

    print("VOC XML files found:", len(xml_files))

    for xml_file in xml_files:
        output_txt = voc_output / (xml_file.stem + ".txt")

        fmt.voc_to_yolo(
            xml_file,
            output_txt,
            voc_classes
        )

    print("VOC -> YOLO completed")
    print("YOLO files created:", len(list(voc_output.glob("*.txt"))))
    print("Output folder:", voc_output)

# ============================================================
# COCO128 — STATISTICS AND VALIDATION
# ============================================================

def run_coco128():
    print("\n========== COCO128 REPORTS ==========")

    images_dir = DATA_DIR / "coco128" / "images" / "train2017"
    labels_dir = DATA_DIR / "coco128" / "labels" / "train2017"
    report_dir = OUTPUT_DIR / "COCO128"

    image_files = sorted(images_dir.glob("*.jpg"))
    all_boxes = []
    issues = []

    for image_file in image_files:
        label_file = labels_dir / (image_file.stem + ".txt")

        if not label_file.exists():
            continue

        try:
            boxes = fmt.load_yolo_annotations(
                label_file,
                image_path=image_file
            )

            all_boxes.extend(boxes)

            width, height = fmt.image_size(image_file)

            issues.extend(
                fmt.validate_boxes(boxes, width, height, num_classes=80)
            )

        except (ValueError, OSError) as error:
            issues.append({
                "file": str(label_file),
                "box": "",
                "reason": str(error)
            })

    # Statistics
    image_names = [image.name for image in image_files]

    statistics = fmt.calculate_dataset_statistics(
        all_boxes, image_names
    )

    saved_files = fmt.save_statistics(
        statistics, report_dir / "statistics"
    )

    # Check image/label pairs
    issues.extend(
        fmt.validate_dataset_files(
            images_dir, labels_dir
        )
    )

    # Save validation report
    validation_path = fmt.save_validation_issues(
        issues,
        report_dir / "validation" / "validation_issues.csv"
    )

    print("Total images:", statistics["total_images"])
    print("Total boxes:", len(all_boxes))
    print("Validation issues:", len(issues))
    print("Statistics files:", saved_files)
    print("Validation report:", validation_path)

# ============================================================
# MAIN — RUN ALL PARTS
# ============================================================

def main():
    print("========== ANNOLAB START ==========")

    if not COCO_JSON.is_file():
        print("Dataset not found:", COCO_JSON)
        return

    boxes = run_b1()
    run_b2(boxes)
    run_b3(boxes)
    run_b4()
    run_coco128()

    print("\n========== ANNOLAB FINISHED ==========")


if __name__ == "__main__":
    main()

# ============================================================
# Save bounding boxes in YOLO format
# ============================================================

def save_yolo_annotations(
    boxes,
    output_path,
    image_width,
    image_height
):
    _check_size(image_width, image_height)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for box in boxes:
            x_center = ((box.x1 + box.x2) / 2) / image_width
            y_center = ((box.y1 + box.y2) / 2) / image_height
            width = box.width / image_width
            height = box.height / image_height

            file.write(
                f"{box.class_id} "
                f"{x_center:.8f} "
                f"{y_center:.8f} "
                f"{width:.8f} "
                f"{height:.8f}\n"
            )

    return str(output_path)

