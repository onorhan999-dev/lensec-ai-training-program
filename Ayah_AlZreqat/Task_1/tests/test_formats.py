
"""
========================================================
TASK 1 — PART B: ANNOTATION FORMATS AND DATASET TOOLKIT
PYTEST TESTS
========================================================

B1 — Build the Reader
B2 — Compute Statistics
B3 — Validate the Dataset
B4 — Convert Between Formats

Purpose:
Verify the implementation in annolab/formats.py
using small, hand-made test data.

ملاحظة:
نجاح الاختبارات يعني أن الحالات المكتوبة هنا نجحت،
ولا يعني وحده أن جميع متطلبات Part B تم اختبارها.
"""

import json
import math

import pytest

from annolab.formats import (
    Box,
    image_size,
    load_yolo_annotations,
    load_voc_annotations,
    load_coco_annotations,
    detect_annotation_format,
    validate_boxes,
    save_yolo_annotations,
    boxes_to_coco,
    save_coco_json,
)


# ========================================================
# PART B1 — BUILD THE READER
# ========================================================


# --------------------------------------------------------
# Requirement B1.1 — Common Box Structure
#
# المطلوب:
# إنشاء Dataclass موحد للمربعات يحتوي:
# - Image name
# - Class name
# - x1, y1, x2, y2 in pixels
# - Optional confidence
#
# What we tested:
# التأكد من حساب العرض والارتفاع والمساحة.
# --------------------------------------------------------

def test_box_dimensions():
    box = Box(0, 10, 20, 110, 220)

    assert box.width == 100
    assert box.height == 200
    assert box.area == 20000


# --------------------------------------------------------
# Requirement B1.2 — YOLO Annotation Loader
#
# المطلوب:
# قراءة YOLO TXT وتحويل الإحداثيات من
# Normalized Coordinates إلى Pixels.
#
# What we tested:
# حفظ مربع بصيغة YOLO ثم قراءته مرة ثانية.
# التأكد أن فرق الإحداثيات لا يتجاوز 1 Pixel.
# --------------------------------------------------------

def test_yolo_roundtrip(tmp_path):
    original = [Box(0, 100, 50, 300, 250)]

    path = tmp_path / "labels.txt"

    save_yolo_annotations(
        original,
        path,
        640,
        426
    )

    restored = load_yolo_annotations(
        path,
        640,
        426
    )

    assert len(restored) == 1

    for coord in ("x1", "y1", "x2", "y2"):
        assert abs(
            getattr(original[0], coord)
            - getattr(restored[0], coord)
        ) <= 1


# --------------------------------------------------------
# Requirement B1.3 — Detect Annotation Format
#
# المطلوب:
# اكتشاف نوع Annotation:
# TXT  -> YOLO
# XML  -> VOC
# JSON -> COCO
#
# What we tested:
# إنشاء ملفات صغيرة ثم التأكد من اكتشاف صيغتها.
#
# Fix:
# الاختبار القديم استخدم أسماء ملفات غير موجودة.
# لذلك ننشئ ملفات حقيقية باستخدام tmp_path.
# --------------------------------------------------------

def test_format_detection(tmp_path):
    yolo_file = tmp_path / "labels.txt"
    voc_file = tmp_path / "labels.xml"
    coco_file = tmp_path / "labels.json"

    yolo_file.write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8"
    )

    voc_file.write_text(
        "<annotation></annotation>",
        encoding="utf-8"
    )

    coco_file.write_text(
        json.dumps({
            "images": [],
            "annotations": [],
            "categories": []
        }),
        encoding="utf-8"
    )

    assert detect_annotation_format(yolo_file) == "YOLO"
    assert detect_annotation_format(voc_file) == "VOC"
    assert detect_annotation_format(coco_file) == "COCO"


# --------------------------------------------------------
# Requirement B1.4 — Empty YOLO Annotation File
#
# المطلوب:
# التعامل مع ملف Label فارغ.
#
# What we tested:
# قراءة ملف فارغ يجب أن ترجع قائمة Boxes فارغة.
# --------------------------------------------------------

def test_empty_yolo_file(tmp_path):
    path = tmp_path / "empty.txt"

    path.write_text(
        "",
        encoding="utf-8"
    )

    boxes = load_yolo_annotations(
        path,
        640,
        426
    )

    assert boxes == []


# --------------------------------------------------------
# Requirement B1.5 — Pascal VOC Loader
#
# المطلوب:
# قراءة XML واستخراج:
# - Class name
# - Bounding Box coordinates
# - Image name
#
# What we tested:
# التأكد من قراءة الكلاس وتحويل الإحداثيات.
#
# Fix:
# الكود الحالي يعتبر إحداثيات VOC بنظام
# 1-based inclusive، ولذلك يطرح 1 من xmin/ymin.
# الاختبار الآن يفحص هذه القاعدة بشكل صريح.
# --------------------------------------------------------

def test_voc_loader(tmp_path):
    xml_path = tmp_path / "test.xml"

    xml_path.write_text(
        "<annotation>"
        "<filename>test.jpg</filename>"
        "<object>"
        "<name>person</name>"
        "<bndbox>"
        "<xmin>10</xmin>"
        "<ymin>20</ymin>"
        "<xmax>110</xmax>"
        "<ymax>220</ymax>"
        "</bndbox>"
        "</object>"
        "</annotation>",
        encoding="utf-8"
    )

    boxes = load_voc_annotations(
        xml_path,
        ["person"]
    )

    assert len(boxes) == 1

    assert boxes[0] == Box(
        class_id=0,
        x1=9,
        y1=19,
        x2=110,
        y2=220,
        image_name="test.jpg",
        class_name="person"
    )


# --------------------------------------------------------
# Requirement B1.6 — COCO Annotation Loader
#
# المطلوب:
# قراءة COCO JSON وتحويل:
# [x, y, width, height]
# إلى:
# [x1, y1, x2, y2]
#
# What we tested:
# - قراءة Category ID
# - استخراج Class Name
# - تحويل الإحداثيات إلى Pixels
#
# Fix:
# أضفنا class_name="person" إلى المتوقع،
# لأن اسم الكلاس مطلوب في Box.
#
# ملاحظة:
# ملف الاختبار لا يحتوي على file_name.
# الكود يجب أن يتعامل مع غيابه دون KeyError.
# --------------------------------------------------------

def test_coco_loader(tmp_path):
    json_path = tmp_path / "test.json"

    data = {
        "images": [
            {
                "id": 1,
                "width": 640,
                "height": 426
            }
        ],

        "categories": [
            {
                "id": 1,
                "name": "person"
            }
        ],

        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 20, 100, 200],
                "area": 20000,
                "iscrowd": 0
            }
        ]
    }

    json_path.write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    boxes = load_coco_annotations(
        json_path,
        1
    )

    assert len(boxes) == 1

    assert boxes[0] == Box(
        class_id=0,
        x1=10,
        y1=20,
        x2=110,
        y2=220,
        image_name=None,
        class_name="person"
    )


# ========================================================
# PART B2 — COMPUTE STATISTICS
# ========================================================

# --------------------------------------------------------
# Requirement B2 — Dataset Statistics
#
# المطلوب:
# - Number of boxes per class
# - Number of images per class
# - Total images
# - Images without boxes
# - Average boxes per image
# - COCO size groups
# - Width, height and aspect ratio statistics
# - Top 10 images
# - Save CSV, JSON and bar chart
#
# Current status:
# الدوال موجودة في annolab/formats.py.
# لكن الاختبارات الأصلية التي أرسلتِها
# لا تحتوي على اختبار مخصص للإحصائيات.
#
# لذلك لا نعتبر هذا الجزء مختبرًا بعد.
# --------------------------------------------------------


# ========================================================
# PART B3 — VALIDATE THE DATASET
# ========================================================


# --------------------------------------------------------
# Requirement B3.1 — Valid Bounding Box
#
# المطلوب:
# التأكد أن المربع الصحيح لا ينتج أخطاء.
#
# What we tested:
# مربع داخل حدود الصورة ومساحته موجبة.
# --------------------------------------------------------

def test_valid_box():
    boxes = [
        Box(0, 10, 20, 100, 200)
    ]

    errors = validate_boxes(
        boxes,
        640,
        426
    )

    assert errors == []


# --------------------------------------------------------
# Requirement B3.2 — Out-of-Bounds Box
#
# المطلوب:
# اكتشاف Bounding Box خارج حدود الصورة.
#
# What we tested:
# x1 قيمة سالبة.
# --------------------------------------------------------

def test_invalid_box():
    boxes = [
        Box(0, -5, 20, 100, 200)
    ]

    errors = validate_boxes(
        boxes,
        640,
        426
    )

    assert len(errors) == 1


# --------------------------------------------------------
# Requirement B3.3 — NaN Coordinates
#
# المطلوب:
# اكتشاف الإحداثيات غير الصالحة.
#
# What we tested:
# استخدام NaN داخل Bounding Box.
# --------------------------------------------------------

def test_nan_coordinates():
    box = Box(
        0,
        math.nan,
        10,
        100,
        100
    )

    errors = validate_boxes(
        [box],
        640,
        480
    )

    assert any(
        "Invalid coordinates" in error["reason"]
        for error in errors
    )

# --------------------------------------------------------
# Requirement B3.4 — Infinite Coordinates
#
# المطلوب:
# اكتشاف الإحداثيات اللانهائية.
#
# What we tested:
# استخدام Infinity داخل Bounding Box.
# --------------------------------------------------------

def test_infinite_coordinates():
    box = Box(
        0,
        10,
        10,
        math.inf,
        100
    )

    errors = validate_boxes(
        [box],
        640,
        480
    )

    assert any(
    "Invalid coordinates" in error["reason"]
    for error in errors
)


# --------------------------------------------------------
# Requirement B3.5 — Negative Class ID
#
# المطلوب:
# اكتشاف Class ID غير صالح.
#
# What we tested:
# Class ID سالب.
# --------------------------------------------------------

def test_negative_class_id():
    box = Box(
        -1,
        10,
        10,
        100,
        100
    )

    errors = validate_boxes(
        [box],
        640,
        480
    )

    assert any(
        "Invalid class ID" in error["reason"]
        for error in errors
    )


# --------------------------------------------------------
# Requirement B3.6 — Class ID Out of Range
#
# المطلوب:
# اكتشاف Class ID خارج عدد الكلاسات.
#
# What we tested:
# وجود 3 Classes مع Box يحمل Class ID = 5.
# --------------------------------------------------------

def test_class_id_out_of_range():
    box = Box(
        5,
        10,
        10,
        100,
        100
    )

    errors = validate_boxes(
        [box],
        640,
        480,
        num_classes=3
    )

    assert any(
        "Invalid class ID" in error["reason"]
        for error in errors
    )


# --------------------------------------------------------
# Requirement B3.7 — Invalid Image Dimensions
#
# المطلوب:
# رفض أبعاد الصور غير الصحيحة.
#
# What we tested:
# Image Width = 0
# --------------------------------------------------------

def test_invalid_image_dimensions():
    box = Box(
        0,
        10,
        10,
        100,
        100
    )

    with pytest.raises(ValueError):
        validate_boxes(
            [box],
            0,
            480
        )


# ========================================================
# PART B4 — CONVERT BETWEEN FORMATS
# ========================================================


# --------------------------------------------------------
# Requirement B4.1 — COCO Category Mapping
#
# المطلوب:
# التعامل مع COCO Category IDs غير المتسلسلة.
#
# What we tested:
# تحويل Internal Class ID = 79
# إلى Original COCO Category ID = 90.
# --------------------------------------------------------

def test_coco_category_mapping():
    category_ids = (
        list(range(1, 12))
        + list(range(13, 26))
        + [
            27, 28, 31, 32, 33, 34, 35, 36,
            37, 38, 39, 40, 41, 42, 43, 44,
            46, 47, 48, 49, 50, 51, 52, 53,
            54, 55, 56, 57, 58, 59, 60, 61,
            62, 63, 64, 65, 67, 70, 72, 73,
            74, 75, 76, 77, 78, 79, 80, 81,
            82, 84, 85, 86, 87, 88, 89, 90
        ]
    )

    assert len(category_ids) == 80

    box = Box(
        79,
        10,
        20,
        100,
        200
    )

    annotations = boxes_to_coco(
        [box],
        image_id=1,
        category_ids=category_ids
    )

    assert annotations[0]["category_id"] == 90


# --------------------------------------------------------
# Requirement B4.2 — Save COCO JSON
#
# المطلوب:
# حفظ بيانات COCO مع Category IDs الصحيحة.
#
# What we tested:
# - حفظ JSON
# - Category ID Mapping
# - Category Name
# --------------------------------------------------------

def test_save_coco_json_mapping(tmp_path):
    output_file = (
        tmp_path / "test_mapping.json"
    )

    boxes = [
        Box(1, 10, 20, 100, 200)
    ]

    save_coco_json(
        boxes=boxes,
        output_path=output_file,
        image_id=1,
        image_width=640,
        image_height=480,
        class_names=["person", "car"],
        category_ids=[1, 90]
    )

    with open(
        output_file,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    assert (
        data["annotations"][0]["category_id"]
        == 90
    )

    assert data["categories"][1]["id"] == 90

    assert (
        data["categories"][1]["name"]
        == "car"
    )


# --------------------------------------------------------
# Requirement B4.3 — COCO -> YOLO -> COCO Round Trip
#
# المطلوب:
# إثبات أن الإحداثيات بعد التحويل
# لا تختلف عن الأصل بأكثر من 1 Pixel.
#
# What we tested:
# - حفظ YOLO
# - قراءة YOLO
# - تحويل المربعات إلى COCO
# - التأكد من Category ID
# - مقارنة الإحداثيات الأصلية بالمسترجعة
#
# Fix:
# الاختبار القديم استخدم __dict__.values()
# وهذا شمل image_name وclass_name.
#
# المقارنة الصحيحة تكون للإحداثيات الرقمية فقط.
# --------------------------------------------------------

def test_coco_yolo_coco_roundtrip(tmp_path):
    original = [
        Box(1, 10, 20, 100, 200)
    ]

    category_ids = [1, 90]

    yolo_file = (
        tmp_path / "labels.txt"
    )

    save_yolo_annotations(
        original,
        yolo_file,
        640,
        480
    )

    restored = load_yolo_annotations(
        yolo_file,
        640,
        480
    )

    coco = boxes_to_coco(
        restored,
        image_id=1,
        category_ids=category_ids
    )

    assert coco[0]["category_id"] == 90

    assert len(restored) == len(original)

    assert (
        restored[0].class_id
        == original[0].class_id
    )

    for coord in ("x1", "y1", "x2", "y2"):
        assert abs(
            getattr(original[0], coord)
            - getattr(restored[0], coord)
        ) <= 1

    # التأكد من COCO Bounding Box:
    # [x, y, width, height]

    expected_bbox = [
        original[0].x1,
        original[0].y1,
        original[0].width,
        original[0].height
    ]

    for expected, actual in zip(
        expected_bbox,
        coco[0]["bbox"]
    ):
        assert abs(expected - actual) <= 1
