
import cv2
import configparser
from pathlib import Path


# ============================================================
# Function: Images to Video
# الهدف: تحويل مجموعة صور إلى فيديو MP4
# مع قراءة FPS تلقائيًا من ملف seqinfo.ini الخاص بـ MOT17
# ============================================================

def images_to_video(sequence_dir, output_path):

    # --------------------------------------------------------
    # Step 1: Define Paths
    # تحديد مسارات الملفات والمجلدات
    # --------------------------------------------------------

    # تحويل مسار MOT17 إلى Path للتعامل مع الملفات بسهولة
    sequence_folder = Path(sequence_dir)

    # تحديد مكان ملف معلومات التسلسل
    config_path = sequence_folder / "seqinfo.ini"

    # التأكد من وجود ملف seqinfo.ini
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing seqinfo.ini: {config_path}"
        )

    # --------------------------------------------------------
    # Step 2: Read seqinfo.ini
    # قراءة معلومات التسلسل باستخدام configparser
    # --------------------------------------------------------

    # إنشاء قارئ لملفات INI
    config = configparser.ConfigParser()

    # قراءة ملف seqinfo.ini
    config.read(config_path)

    # الوصول إلى قسم Sequence داخل الملف
    sequence = config["Sequence"]

    # قراءة عدد الإطارات في الثانية
    fps = int(sequence["frameRate"])

    # قراءة عرض وارتفاع الصور
    width = int(sequence["imWidth"])
    height = int(sequence["imHeight"])

    # قراءة اسم مجلد الصور من seqinfo.ini
    image_dir = sequence["imDir"]

    # قراءة امتداد الصور مثل .jpg
    image_extension = sequence["imExt"]

    # التأكد أن FPS صالح
    if fps <= 0:
        raise ValueError("FPS must be greater than zero")

    # --------------------------------------------------------
    # Step 3: Find and Sort Images
    # تحديد مكان الصور وترتيبها
    # --------------------------------------------------------

    # بناء المسار الكامل لمجلد الصور
    image_folder = sequence_folder / image_dir

    # البحث عن الصور حسب الامتداد الموجود في seqinfo.ini
    image_files = sorted(
        image_folder.glob(f"*{image_extension}")
    )

    # التأكد من وجود صور
    if not image_files:
        raise ValueError(
            f"No images found in: {image_folder}"
        )

    # --------------------------------------------------------
    # Step 4: Prepare Output Path
    # تجهيز مكان حفظ الفيديو الناتج
    # --------------------------------------------------------

    # تحويل مسار الفيديو الناتج إلى Path
    output_path = Path(output_path)

    # إنشاء مجلد الإخراج إذا لم يكن موجودًا
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Step 5: Create Video Writer
    # إنشاء ملف الفيديو وتحديد خصائصه
    # --------------------------------------------------------

    # تحديد Codec المستخدم لإنشاء فيديو MP4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # إنشاء VideoWriter باستخدام FPS والأبعاد من seqinfo.ini
    video_writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    # التأكد أن الفيديو تم فتحه للكتابة بنجاح
    if not video_writer.isOpened():
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    # --------------------------------------------------------
    # Step 6: Read Images and Write Video
    # قراءة الصور واحدة واحدة وإضافتها للفيديو
    # --------------------------------------------------------

    written_frames = 0

    try:
        # المرور على الصور بالترتيب
        for image_path in image_files:

            # قراءة الصورة الحالية
            frame = cv2.imread(str(image_path))

            # التأكد أن الصورة انقرأت بنجاح
            if frame is None:
                raise ValueError(
                    f"Could not read image: {image_path}"
                )

            # التحقق من أبعاد الصورة
            # جميع الصور لازم تكون بنفس الأبعاد
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Image size mismatch: {image_path}"
                )

            # إضافة الصورة الحالية كإطار للفيديو
            video_writer.write(frame)

            # زيادة عدد الإطارات المكتوبة
            written_frames += 1

    finally:
        # إغلاق الفيديو وتحرير الموارد
        # حتى لو حدث خطأ أثناء المعالجة
        video_writer.release()

    # --------------------------------------------------------
    # Step 7: Print Results
    # عرض معلومات الفيديو الناتج
    # --------------------------------------------------------

    # حساب مدة الفيديو من عدد الصور و FPS
    duration = written_frames / fps

    print("Video saved successfully:", output_path)
    print("FPS:", fps)
    print("Resolution:", width, "x", height)
    print("Total Frames:", written_frames)
    print("Duration:", round(duration, 2), "seconds")

    # إرجاع مسار الفيديو الناتج
    return output_path


# ============================================================
# Run File Directly
# هذا الجزء للتجربة باستخدام زر Run في VS Code
# ============================================================

if __name__ == "__main__":

    # غيّري المسار حسب اسم مجلد MOT17 الموجود عندك
    sequence_dir = r"C:\Lensec_Training\task1\task1_data\MOT17\train\MOT17-02-FRCNN"

    # تحديد مكان حفظ الفيديو الناتج
    output_path = r"C:\Lensec_Training\task1\output\mot_video.mp4"

    # استدعاء الدالة لتحويل الصور إلى فيديو
    images_to_video(sequence_dir, output_path)
