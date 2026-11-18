
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from pathlib import Path
from PIL import Image
import xml.etree.ElementTree as ET
import json
import math


# ============================================================
# PART B1 — BUILD THE READER
# ============================================================


# ============================================================
# POINT 1
# Define one Box structure (a dataclass) with:
# - Image name
# - Class name
# - x1, y1, x2, y2 in pixels
# - Optional confidence
#
# الشرح:
# إنشاء هيكل موحد لتخزين Bounding Boxes
# بغض النظر عن صيغة ملف Annotation.
# ============================================================

@dataclass
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    image_name: Optional[str] = None
    class_name: Optional[str] = None
    confidence: Optional[float] = None

    iscrowd: int = 0
    truncated: int = 0
    difficult: int = 0

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)

    @property
    def aspect_ratio(self):
        if self.height <= 0:
            return None
        return self.width / self.height


# ============================================================
# POINT 2
# Write one loader per format, each returning the same
# structure, and a function that detects the format
# from a folder or file.
#
# الشرح:
# قراءة YOLO وVOC وCOCO وإرجاع قائمة Box.
# ============================================================


# Helper: Validate image dimensions

def _check_size(width, height):
    if not all(
        isinstance(v, (int, float))
        and math.isfinite(v)
        and v > 0
        for v in (width, height)
    ):
        raise ValueError(
            "Image dimensions must be positive and finite"
        )


# Helper: Find class name using class ID

def _class_name(class_id, class_names):
    if class_names is None:
        return None

    if isinstance(class_names, dict):
        return class_names.get(class_id)

    if 0 <= class_id < len(class_names):
        return class_names[class_id]

    return None


# ------------------------------------------------------------
# POINT 2A — YOLO LOADER
#
# Read YOLO TXT files.
# Return Box objects.
#
# Uses the conversion helper defined in Point 3.
# ------------------------------------------------------------

def load_yolo_annotations(
    label_path,
    image_width=None,
    image_height=None,
    class_names=None,
    image_name=None,
    image_path=None
):
    label_path = Path(label_path)

    if not label_path.is_file():
        raise FileNotFoundError(
            f"File not found: {label_path}"
        )

    if image_path is not None:
        image_width, image_height = image_size(image_path)
        image_name = image_name or Path(image_path).name

    _check_size(image_width, image_height)

    image_name = image_name or (
        label_path.stem + ".jpg"
    )

    boxes = []

    with open(label_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.strip().split()

            if not values:
                continue

            if len(values) not in (5, 6):
                raise ValueError(
                    f"Invalid YOLO annotation at line {line_number}"
                )

            class_id = int(values[0])

            x_center, y_center, w, h = map(
                float, values[1:5]
            )

            confidence = (
                float(values[5])
                if len(values) == 6
                else None
            )

            if class_id < 0:
                raise ValueError("Invalid class ID")

            if not all(
                math.isfinite(v)
                for v in (x_center, y_center, w, h)
            ):
                raise ValueError("Invalid YOLO coordinates")

            # Conversion is implemented in Point 3.
            x1, y1, x2, y2 = yolo_to_pixels(
                x_center, y_center, w, h,
                image_width, image_height
            )

            boxes.append(
                Box(
                    class_id=class_id,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    image_name=image_name,
                    class_name=_class_name(
                        class_id, class_names
                    ),
                    confidence=confidence
                )
            )

    return boxes


# ------------------------------------------------------------
# POINT 2B — PASCAL VOC LOADER
#
# Read Pascal VOC XML files.
# Return Box objects with pixel coordinates.
# ------------------------------------------------------------

def load_voc_annotations(xml_path, class_names=None):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_name = root.findtext("filename")

    if not image_name:
        image_name = Path(xml_path).stem + ".jpg"

    boxes = []

    for obj in root.findall("object"):
        class_name = obj.findtext("name")

        if not class_name:
            raise ValueError("Missing VOC class name")

        if class_names is None:
            class_id = -1

        elif isinstance(class_names, dict):
            mapping = {
                name: class_id
                for class_id, name in class_names.items()
            }

            if class_name not in mapping:
                raise ValueError(
                    f"Unknown class: {class_name}"
                )

            class_id = mapping[class_name]

        else:
            if class_name not in class_names:
                raise ValueError(
                    f"Unknown class: {class_name}"
                )

            class_id = class_names.index(class_name)

        bbox = obj.find("bndbox")

        if bbox is None:
            raise ValueError("Missing VOC bounding box")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        boxes.append(
            Box(
                class_id=class_id,
                x1=xmin - 1,
                y1=ymin - 1,
                x2=xmax,
                y2=ymax,
                image_name=image_name,
                class_name=class_name,
                truncated=int(
                    obj.findtext("truncated", "0")
                ),
                difficult=int(
                    obj.findtext("difficult", "0")
                )
            )
        )

    return boxes


# ------------------------------------------------------------
# POINT 2C — COCO LOADER
#
# Read COCO JSON files.
# Convert [x, y, width, height] to pixel corners.
# Return Box objects.
# ------------------------------------------------------------

def load_coco_annotations(json_path, image_id=None):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    categories = sorted(
        data.get("categories", []),
        key=lambda category: category["id"]
    )

    category_mapping = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    category_names = {
        category["id"]: category["name"]
        for category in categories
    }

    images = {
        image["id"]: image.get("file_name")
        for image in data.get("images", [])
    }

    boxes = []

    for ann in data.get("annotations", []):
        if image_id is not None and ann["image_id"] != image_id:
            continue

        x, y, w, h = ann["bbox"]
        category_id = ann["category_id"]

        boxes.append(
            Box(
                class_id=category_mapping.get(
                    category_id, -1
                ),
                x1=x,
                y1=y,
                x2=x + w,
                y2=y + h,
                image_name=images.get(ann["image_id"]),
                class_name=category_names.get(category_id),
                confidence=ann.get("score"),
                iscrowd=int(ann.get("iscrowd", 0))
            )
        )

    return boxes


# ------------------------------------------------------------
# POINT 2D — FORMAT DETECTION
#
# Detect annotation format from a file or folder.
# ------------------------------------------------------------

def detect_annotation_format(file_path):
    path = Path(file_path)

    if path.is_file():
        extension = path.suffix.lower()

        if extension == ".txt":
            return "YOLO"

        if extension == ".xml":
            return "VOC"

        if extension == ".json":
            return "COCO"

        raise ValueError(
            f"Unsupported annotation format: {extension}"
        )

    if path.is_dir():
        if next(path.rglob("*.json"), None):
            return "COCO"

        if next(path.rglob("*.xml"), None):
            return "VOC"

        if (path / "labels").is_dir():
            return "YOLO"

        if (path / "data.yaml").exists():
            return "YOLO"

        for txt in path.rglob("*.txt"):
            for line in txt.read_text(
                encoding="utf-8"
            ).splitlines():
                values = line.split()

                if len(values) not in (5, 6):
                    continue

                try:
                    int(values[0])
                    list(map(float, values[1:]))
                    return "YOLO"
                except ValueError:
                    continue

        raise ValueError(
            f"Cannot detect format: {path}"
        )

    raise FileNotFoundError(path)


# ============================================================
# POINT 3
# Convert YOLO values to pixels using the real image size.
# Read without decoding the whole image where possible.
#
# الشرح:
# 1. Read real image width and height using Pillow.
# 2. Convert normalized YOLO values to pixel coordinates.
# 3. Return x1, y1, x2, y2.
# ============================================================


# POINT 3A — Read image dimensions efficiently

def image_size(image_path):
    with Image.open(image_path) as image:
        return image.size


# POINT 3B — Convert YOLO normalized values to pixels

def yolo_to_pixels(
    x_center, y_center, w, h,
    image_width, image_height
):
    x1 = (x_center - w / 2) * image_width
    y1 = (y_center - h / 2) * image_height
    x2 = (x_center + w / 2) * image_width
    y2 = (y_center + h / 2) * image_height

    return x1, y1, x2, y2
# ============================================================
# B2 — COMPUTE STATISTICS
# ============================================================

# POINT 1
# Number of boxes per class,
# and number of images per class.

# ============================================================
# B2 — COMPUTE STATISTICS
# ============================================================

from collections import Counter, defaultdict
from statistics import mean, median
import csv


# ============================================================
# POINT 1
# Number of boxes per class, and number of images per class.
#
# المطلوب:
# - Count bounding boxes for each class.
# - Count unique images containing each class.
# ============================================================

def count_boxes_and_images(boxes):
    boxes_per_class = Counter()
    images_per_class = defaultdict(set)

    for box in boxes:
        class_name = box.class_name or str(box.class_id)

        boxes_per_class[class_name] += 1
        images_per_class[class_name].add(box.image_name)

    return {
        "boxes_per_class": dict(boxes_per_class),
        "images_per_class": {
            name: len(images)
            for name, images in images_per_class.items()
        }
    }


# ============================================================
# POINT 2
# Total images, images with no boxes,
# and average boxes per image.
#
# المطلوب:
# - Total number of images.
# - Images with zero bounding boxes.
# - Average number of boxes per image.
# ============================================================

def calculate_image_statistics(boxes, image_names):
    image_names = set(image_names)
    boxes_per_image = Counter()

    for box in boxes:
        if box.image_name in image_names:
            boxes_per_image[box.image_name] += 1

    empty_images = sorted(
        name for name in image_names
        if boxes_per_image[name] == 0
    )

    total_images = len(image_names)

    average = (
        sum(boxes_per_image.values()) / total_images
        if total_images > 0
        else 0
    )

    return {
        "total_images": total_images,
        "images_with_no_boxes": len(empty_images),
        "empty_image_names": empty_images,
        "average_boxes_per_image": average
    }


# ============================================================
# POINT 3
# Box size groups using COCO rule:
# Small < 32x32 area
# Medium up to 96x96
# Large above 96x96
#
# المطلوب:
# Classify bounding boxes by their area.
# ============================================================

def calculate_box_sizes(boxes):
    sizes = Counter({
        "small": 0,
        "medium": 0,
        "large": 0
    })

    for box in boxes:
        if box.width <= 0 or box.height <= 0:
            continue

        area = box.width * box.height

        if area < 32 ** 2:
            sizes["small"] += 1

        elif area <= 96 ** 2:
            sizes["medium"] += 1

        else:
            sizes["large"] += 1

    return dict(sizes)


# ============================================================
# POINT 4
# Box shape: width, height, aspect ratio
# statistics per class.
#
# المطلوب:
# Calculate shape statistics for each class.
# ============================================================

def calculate_box_shape_statistics(boxes):
    class_data = defaultdict(
        lambda: {
            "widths": [],
            "heights": [],
            "aspect_ratios": []
        }
    )

    for box in boxes:
        if box.width <= 0 or box.height <= 0:
            continue

        class_name = box.class_name or str(box.class_id)

        class_data[class_name]["widths"].append(box.width)
        class_data[class_name]["heights"].append(box.height)
        class_data[class_name]["aspect_ratios"].append(
            box.width / box.height
        )

    results = {}

    for class_name, data in class_data.items():
        widths = data["widths"]
        heights = data["heights"]
        ratios = data["aspect_ratios"]

        results[class_name] = {
            "count": len(widths),
            "width_mean": mean(widths),
            "width_median": median(widths),
            "width_min": min(widths),
            "width_max": max(widths),
            "height_mean": mean(heights),
            "height_median": median(heights),
            "height_min": min(heights),
            "height_max": max(heights),
            "aspect_ratio_mean": mean(ratios),
            "aspect_ratio_median": median(ratios),
            "aspect_ratio_min": min(ratios),
            "aspect_ratio_max": max(ratios)
        }

    return results


# ============================================================
# POINT 5
# The 10 images with the most boxes.
#
# المطلوب:
# Find the top 10 images by bounding box count.
# ============================================================

def get_top_10_images(boxes):
    counts = Counter(
        box.image_name
        for box in boxes
        if box.image_name is not None
    )

    return [
        {
            "image_name": image_name,
            "box_count": count
        }
        for image_name, count in counts.most_common(10)
    ]


# ============================================================
# COMBINE POINTS 1–5
# Calculate all dataset statistics.
#
# image_names must include ALL dataset images,
# including images with no annotations.
# ============================================================

def calculate_dataset_statistics(boxes, image_names):
    class_counts = count_boxes_and_images(boxes)

    image_stats = calculate_image_statistics(
        boxes, image_names
    )

    return {
        **class_counts,
        **image_stats,
        "box_size_groups": calculate_box_sizes(boxes),
        "box_shape_per_class": (
            calculate_box_shape_statistics(boxes)
        ),
        "top_10_images": get_top_10_images(boxes)
    }


# ============================================================
# POINT 6
# Save results as:
# - CSV
# - JSON summary
# - Bar chart of boxes per class
#
# المطلوب:
# Export calculated statistics to output files.
# ============================================================

def save_statistics(statistics, output_dir):
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON summary
    json_path = output_dir / "statistics.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            statistics,
            file,
            indent=4,
            ensure_ascii=False
        )

    # 2. Save boxes and images per class as CSV
    csv_path = output_dir / "class_statistics.csv"

    boxes_per_class = statistics["boxes_per_class"]
    images_per_class = statistics["images_per_class"]

    class_names = sorted(
        set(boxes_per_class) | set(images_per_class)
    )

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "class_name",
            "number_of_boxes",
            "number_of_images"
        ])

        for class_name in class_names:
            writer.writerow([
                class_name,
                boxes_per_class.get(class_name, 0),
                images_per_class.get(class_name, 0)
            ])

    # 3. Save box shape statistics as CSV
    shape_path = output_dir / "box_shape_statistics.csv"

    shape_stats = statistics["box_shape_per_class"]

    with open(
        shape_path, "w", newline="", encoding="utf-8"
    ) as file:
        if shape_stats:
            fieldnames = [
                "class_name",
                *next(iter(shape_stats.values())).keys()
            ]

            writer = csv.DictWriter(
                file, fieldnames=fieldnames
            )
            writer.writeheader()

            for class_name, values in shape_stats.items():
                writer.writerow({
                    "class_name": class_name,
                    **values
                })
        else:
            writer = csv.writer(file)
            writer.writerow(["class_name"])

    # 4. Save top 10 images as CSV
    top_path = output_dir / "top_10_images.csv"

    with open(
        top_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "box_count"])

        for item in statistics["top_10_images"]:
            writer.writerow([
                item["image_name"],
                item["box_count"]
            ])

    # 5. Save bar chart
    chart_path = output_dir / "boxes_per_class.png"

    plt.figure(figsize=(12, 6))

    plt.bar(
        list(boxes_per_class.keys()),
        list(boxes_per_class.values())
    )

    plt.xlabel("Class")
    plt.ylabel("Number of Boxes")
    plt.title("Bounding Boxes per Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()

    return {
        "json": str(json_path),
        "class_csv": str(csv_path),
        "shape_csv": str(shape_path),
        "top_10_csv": str(top_path),
        "chart": str(chart_path)
    }

# ============================================================
# PART B3 — VALIDATE DATASET
# ============================================================

# ============================================================
# POINT 1
# Detect:
# - Out-of-bounds boxes
# - Zero or negative area boxes
# - Duplicate boxes in the same image
# ============================================================

def validate_boxes(boxes, image_width, image_height, num_classes=None):
    import math

    if (
        not math.isfinite(image_width)
        or not math.isfinite(image_height)
        or image_width <= 0
        or image_height <= 0
    ):
        raise ValueError("Invalid image dimensions")

    issues = []
    seen = set()

    for box in boxes:
        coords = [box.x1, box.y1, box.x2, box.y2]

        def add_issue(reason):
            issues.append({
                "file": box.image_name,
                "box": coords,
                "reason": reason
            })

        # 1. Check invalid coordinates
        if not all(math.isfinite(v) for v in coords):
            add_issue("Invalid coordinates")
            continue

        # 2. Check invalid class IDs
        if (
            not isinstance(box.class_id, int)
            or box.class_id < 0
            or (
                num_classes is not None
                and box.class_id >= num_classes
            )
        ):
            add_issue("Invalid class ID")

                # 3. Check zero or negative area
        if box.width <= 0 or box.height <= 0:
            add_issue("Zero or negative area")

        # 4. Check out-of-bounds boxes
        tolerance = 0.001

        if (
            box.x1 < -tolerance
            or box.y1 < -tolerance
            or box.x2 > image_width + tolerance
            or box.y2 > image_height + tolerance
        ):
            add_issue("Out of bounds")

        # 5. Check duplicate boxes
        key = (
            box.image_name,
            box.class_id,
            box.x1,
            box.y1,
            box.x2,
            box.y2
        )

        if key in seen:
            add_issue("Duplicate box")
        else:
            seen.add(key)

    return issues

# ============================================================
# B3 — POINT 2
# Report:
# - Class ID with no name
# - Label file with no image
# - Image with no label file
# - Empty label files
# ============================================================

def validate_dataset_files(images_dir, labels_dir, boxes=None, class_names=None):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    issues = []

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    label_extensions = {".txt", ".xml"}

    images = {
        path.relative_to(images_dir).with_suffix("").as_posix(): path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    }

    labels = {
        path.relative_to(labels_dir).with_suffix("").as_posix(): path
        for path in labels_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in label_extensions
    }

    # 1. Class ID with no name
    if boxes is not None and class_names is not None:
        for box in boxes:
            if not _class_name(box.class_id, class_names):
                issues.append({
                    "file": box.image_name,
                    "box": [box.x1, box.y1, box.x2, box.y2],
                    "reason": "Class ID with no name"
                })

    # 2. Label file with no image
    for name, label_path in labels.items():
        if name not in images:
            issues.append({
                "file": str(label_path),
                "box": "",
                "reason": "Label without image"
            })

    # 3. Image with no label file
    for name, image_path in images.items():
        if name not in labels:
            issues.append({
                "file": str(image_path),
                "box": "",
                "reason": "Image without label"
            })

    # 4. Empty label files
    for label_path in labels.values():
        if not label_path.read_text(encoding="utf-8").strip():
            issues.append({
                "file": str(label_path),
                "box": "",
                "reason": "Empty label file"
            })

    return issues

# ============================================================
# B3 — POINT 3
# Save validation issues to CSV:
# file, box, reason
# ============================================================

def save_validation_issues(issues, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "box", "reason"])

        for issue in issues:
            writer.writerow([
                issue.get("file", ""),
                json.dumps(issue.get("box", ""), ensure_ascii=False),
                issue.get("reason", "")
            ])

    return str(output_path)




# ============================================================
# PART B4 — CONVERT BETWEEN FORMATS
# ============================================================

# ============================================================
# POINT 1
# Convert Pascal VOC annotations to YOLO format.
# ============================================================

def voc_to_yolo(xml_path, output_txt, class_names):
    # 1. Read VOC annotations
    boxes = load_voc_annotations(xml_path, class_names)

    # 2. Read image dimensions from VOC XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    _check_size(width, height)

    # 3. Create output folder
    output_txt = Path(output_txt)
    output_txt.parent.mkdir(parents=True, exist_ok=True)

    # 4. Convert pixel coordinates to YOLO normalized values
    with open(output_txt, "w", encoding="utf-8") as file:
        for box in boxes:
            x_center = ((box.x1 + box.x2) / 2) / width
            y_center = ((box.y1 + box.y2) / 2) / height
            box_width = box.width / width
            box_height = box.height / height

            file.write(
                f"{box.class_id} "
                f"{x_center:.8f} {y_center:.8f} "
                f"{box_width:.8f} {box_height:.8f}\n"
            )

    return str(output_txt)

# ============================================================
# B4 — POINT 2
# Convert COCO annotations to YOLO format.
# ============================================================

def coco_to_yolo(json_path, output_dir):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Map COCO category IDs to YOLO class IDs
    categories = sorted(
        data["categories"],
        key=lambda category: category["id"]
    )

    class_mapping = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    # Group annotations by image
    annotations_by_image = {}

    for ann in data["annotations"]:
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

    # Convert each image's annotations
    for image in data["images"]:
        image_id = image["id"]
        width = image["width"]
        height = image["height"]

        _check_size(width, height)

        output_txt = output_dir / (
            Path(image["file_name"]).stem + ".txt"
        )

        with open(output_txt, "w", encoding="utf-8") as file:
            for ann in annotations_by_image.get(image_id, []):
                x, y, w, h = ann["bbox"]

                x_center = (x + w / 2) / width
                y_center = (y + h / 2) / height
                box_width = w / width
                box_height = h / height

                class_id = class_mapping[ann["category_id"]]

                file.write(
                    f"{class_id} "
                    f"{x_center:.8f} {y_center:.8f} "
                    f"{box_width:.8f} {box_height:.8f}\n"
                )

    return str(output_dir)


# ============================================================
# B4 — POINT 3
# Convert YOLO annotations to COCO JSON format.
# ============================================================

def yolo_to_coco(labels_dir, images_dir, output_json, class_names):
    labels_dir = Path(labels_dir)
    images_dir = Path(images_dir)
    output_json = Path(output_json)

    output_json.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    categories = [
        {"id": i + 1, "name": name}
        for i, name in enumerate(class_names)
    ]

    annotation_id = 1
    image_id = 1

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for image_path in sorted(images_dir.rglob("*")):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in image_extensions:
            continue

        width, height = image_size(image_path)

        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height
        })

        label_path = labels_dir / (image_path.stem + ".txt")

        if label_path.exists():
            boxes = load_yolo_annotations(
                label_path,
                image_width=width,
                image_height=height,
                class_names=class_names,
                image_name=image_path.name
            )

            for box in boxes:
                if box.class_id >= len(class_names):
                    raise ValueError(
                        f"Invalid class ID: {box.class_id}"
                    )

                annotations.append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": box.class_id + 1,
                    "bbox": [
                        box.x1,
                        box.y1,
                        box.width,
                        box.height
                    ],
                    "area": box.area,
                    "iscrowd": box.iscrowd
                })

                annotation_id += 1

        image_id += 1

    coco_data = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(coco_data, file, indent=4)

    return str(output_json)



# ============================================================
# Additional helpers for YOLO and COCO
# ============================================================

from pathlib import Path
import json


def save_yolo_annotations(boxes, output_path, image_width, image_height):
    _check_size(image_width, image_height)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for box in boxes:
            xc = ((box.x1 + box.x2) / 2) / image_width
            yc = ((box.y1 + box.y2) / 2) / image_height
            w = (box.x2 - box.x1) / image_width
            h = (box.y2 - box.y1) / image_height

            file.write(
                f"{box.class_id} {xc:.8f} {yc:.8f} "
                f"{w:.8f} {h:.8f}\n"
            )


def boxes_to_coco(boxes, image_id, category_ids):
    annotations = []

    for index, box in enumerate(boxes, start=1):
        annotations.append({
            "id": index,
            "image_id": image_id,
            "category_id": category_ids[box.class_id],
            "bbox": [
                box.x1,
                box.y1,
                box.x2 - box.x1,
                box.y2 - box.y1
            ],
            "area": box.area,
            "iscrowd": 0
        })

    return annotations


def save_coco_json(
    boxes,
    output_path,
    image_id,
    image_width,
    image_height,
    class_names,
    category_ids
):
    if len(class_names) != len(category_ids):
        raise ValueError("class_names and category_ids must match")

    _check_size(image_width, image_height)

    data = {
        "images": [{
            "id": image_id,
            "file_name": f"{image_id}.jpg",
            "width": image_width,
            "height": image_height
        }],
        "annotations": boxes_to_coco(
            boxes,
            image_id,
            category_ids
        ),
        "categories": [
            {
                "id": category_id,
                "name": name
            }
            for name, category_id in zip(class_names, category_ids)
        ]
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    return output_path
