
import cv2
import time
import csv
from pathlib import Path


# ============================================================
# Function 1: Get Video Information
# الهدف: قراءة معلومات الفيديو الأصلي
# ============================================================

def get_video_info(video_path):

    # فتح الفيديو باستخدام OpenCV
    # video_path هو مسار الفيديو القادم من cli.py
    video = cv2.VideoCapture(str(video_path))

    # التأكد أن الفيديو انفتح بنجاح
    # إذا الملف غير موجود أو غير قابل للقراءة، نعرض خطأ واضح
    if not video.isOpened():
        video.release()
        raise ValueError(f"Could not open video: {video_path}")

    try:
        # قراءة عدد الإطارات في الثانية
        fps = video.get(cv2.CAP_PROP_FPS)

        # قراءة عدد الإطارات المعلن في معلومات الفيديو
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        # قراءة عرض الفيديو بالبكسل
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))

        # قراءة ارتفاع الفيديو بالبكسل
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # حساب مدة الفيديو بالثواني
        # Duration = Frame Count / FPS
        duration = frame_count / fps if fps > 0 else 0

        # قراءة رمز الترميز المستخدم في الفيديو (FourCC)
        fourcc = int(video.get(cv2.CAP_PROP_FOURCC))

        # تحويل رمز FourCC إلى أحرف مقروءة مثل h264
        codec = "".join(
            chr((fourcc >> (8 * i)) & 255)
            for i in range(4)
        )

        # إرجاع معلومات الفيديو إلى cli.py
        # ثم يقوم cli.py بطباعتها في Terminal
        return {
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration": duration,
            "codec": codec
        }

    finally:
        # إغلاق الفيديو وتحرير الموارد
        # حتى لو حدث خطأ أثناء القراءة
        video.release()


# ============================================================
# Function 2: Extract Frames From Video
# الهدف: استخراج صور من الفيديو حسب الخيارات المحددة
# ============================================================

def extract_frames(
    video_path,          # مسار الفيديو الأصلي
    output_dir,          # مجلد حفظ الصور
    frame_interval=5,    # استخراج صورة كل 5 إطارات افتراضيًا
    start_time=0,        # بداية الاستخراج بالثواني
    end_time=None,       # نهاية الاستخراج، None يعني حتى نهاية الفيديو
    target_fps=None      # عدد الصور المطلوبة في الثانية
):

    # --------------------------------------------------------
    # Step 1: Validate Input Values
    # التأكد من صحة القيم التي أدخلها المستخدم
    # --------------------------------------------------------

    # لا يمكن استخراج صورة كل صفر إطار أو عدد سالب
    if frame_interval <= 0:
        raise ValueError("frame_interval must be greater than zero")

    # وقت البداية لا يمكن أن يكون سالبًا
    if start_time < 0:
        raise ValueError("start_time cannot be negative")

    # وقت النهاية يجب أن يكون أكبر من وقت البداية
    if end_time is not None and end_time <= start_time:
        raise ValueError("end_time must be greater than start_time")

    # --------------------------------------------------------
    # Step 2: Create Output Folder
    # إنشاء مجلد لحفظ الصور
    # --------------------------------------------------------

    # تحويل مسار المجلد إلى Path object
    output_folder = Path(output_dir)

    # إنشاء المجلد إذا لم يكن موجودًا
    # parents=True يسمح بإنشاء المجلدات الفرعية
    # exist_ok=True يمنع ظهور خطأ إذا كان المجلد موجودًا
    output_folder.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Step 3: Open Video
    # فتح الفيديو باستخدام المسار القادم من Terminal
    # --------------------------------------------------------

    video = cv2.VideoCapture(str(video_path))

    # التحقق من نجاح فتح الفيديو
    if not video.isOpened():
        video.release()
        raise ValueError(f"Could not open video: {video_path}")

    try:
        # قراءة FPS الخاص بالفيديو الأصلي
        fps = video.get(cv2.CAP_PROP_FPS)

        # قراءة عدد الإطارات المعلن في ملف الفيديو
        reported_frame_count = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        # التأكد أن FPS صالح
        if fps <= 0:
            raise ValueError("Invalid video FPS")

        # ----------------------------------------------------
        # Step 4: Validate Target FPS
        # التحقق من معدل استخراج الصور المطلوب
        # ----------------------------------------------------

        if target_fps is not None:

            # يجب أن يكون أكبر من صفر
            # ولا يتجاوز FPS الأصلي للفيديو
            if target_fps <= 0 or target_fps > fps:
                raise ValueError(
                    "target_fps must be between 0 and video FPS"
                )

        # ----------------------------------------------------
        # Step 5: Convert Time to Frame Numbers
        # تحويل الوقت من ثوانٍ إلى أرقام إطارات
        # ----------------------------------------------------

        # مثال: 10 ثوانٍ × 25 FPS = الإطار رقم 250
        start_frame = int(start_time * fps)

        # إذا حدد المستخدم وقت نهاية، نحوله إلى رقم إطار
        end_frame = (
            int(end_time * fps)
            if end_time is not None
            else None
        )

        # ----------------------------------------------------
        # Step 6: Initialize Counters
        # تجهيز عدادات الإطارات ووقت المعالجة
        # ----------------------------------------------------

        frame_number = 0     # رقم الإطار الحالي، يبدأ من صفر
        saved_frames = 0     # عدد الصور المحفوظة
        read_frames = 0      # عدد الإطارات المقروءة بنجاح

        # تسجيل وقت بداية المعالجة
        start_processing = time.perf_counter()

        # ----------------------------------------------------
        # Step 7: Read Video Frame by Frame (Streaming)
        # قراءة إطار واحد في كل دورة
        # ----------------------------------------------------

        while True:

            # قراءة الإطار التالي من الفيديو
            # ret = True إذا نجحت القراءة
            # frame = صورة الإطار الحالي
            ret, frame = video.read()

            # إذا انتهى الفيديو أو فشلت القراءة نخرج من الحلقة
            if not ret:
                break

            # نزيد العداد فقط بعد نجاح قراءة الإطار
            read_frames += 1

            # ------------------------------------------------
            # Step 8: Check Selected Time Window
            # التأكد أن الإطار داخل الفترة الزمنية المطلوبة
            # ------------------------------------------------

            # إذا وصلنا إلى وقت النهاية، لا نحفظ إطارات إضافية
            # لكن نستمر بقراءة الفيديو حتى النهاية
            # حتى نتمكن من مقارنة عدد الإطارات الحقيقي بالمعلن
            inside_end = (
                end_frame is None or frame_number < end_frame
            )

            # التأكد أن الإطار بعد وقت البداية
            inside_start = frame_number >= start_frame

            # نعالج الإطار فقط إذا كان داخل الفترة المحددة
            if inside_start and inside_end:

                # رقم الإطار بالنسبة لبداية الفترة المختارة
                relative_frame = frame_number - start_frame

                # --------------------------------------------
                # Step 9: Select Frames
                # تحديد الإطارات التي يجب حفظها
                # --------------------------------------------

                if target_fps is not None:

                    # حساب رقم العينة الحالية
                    # بناءً على معدل الاستخراج المطلوب
                    current_sample = int(
                        relative_frame * target_fps / fps
                    )

                    # حساب رقم العينة السابقة
                    previous_sample = (
                        int((relative_frame - 1) * target_fps / fps)
                        if relative_frame > 0
                        else -1
                    )

                    # نحفظ الصورة عندما نصل إلى عينة جديدة
                    should_save = current_sample > previous_sample

                else:

                    # استخراج صورة كل N إطارات
                    # مثال: N=5 يعني 0، 5، 10، 15...
                    should_save = (
                        relative_frame % frame_interval == 0
                    )

                # --------------------------------------------
                # Step 10: Save Selected Frame
                # حفظ الصورة المختارة
                # --------------------------------------------

                if should_save:

                    # حساب وقت الإطار بالثواني
                    timestamp = frame_number / fps

                    # إنشاء اسم الصورة
                    # مثال: frame_000125_t5.00s.jpg
                    filename = (
                        output_folder
                        / f"frame_{frame_number:06d}_t{timestamp:.2f}s.jpg"
                    )

                    # حفظ الإطار بصيغة JPG
                    success = cv2.imwrite(str(filename), frame)

                    # إظهار خطأ إذا فشل حفظ الصورة
                    if not success:
                        raise IOError(
                            f"Could not save frame: {filename}"
                        )

                    # زيادة عدد الصور المحفوظة
                    saved_frames += 1

            # الانتقال إلى رقم الإطار التالي
            frame_number += 1

        # ----------------------------------------------------
        # Step 11: Compare Frame Counts
        # مقارنة عدد الإطارات المعلن بالعدد الحقيقي
        # ----------------------------------------------------

        print("Reported frame count:", reported_frame_count)
        print("Actual frames read:", read_frames)

        # مقارنة العددين وإظهار تحذير إذا كانا مختلفين
        if reported_frame_count != read_frames:
            print(
                "WARNING: Reported frame count does not "
                "match actual frames read!"
            )
        else:
            print("Frame count verification: MATCH")

        # ----------------------------------------------------
        # Step 12: Calculate Processing Performance
        # حساب وقت المعالجة وسرعتها
        # ----------------------------------------------------

        # حساب الوقت المستغرق منذ بداية القراءة
        processing_time = (
            time.perf_counter() - start_processing
        )

        # عدد الإطارات التي عالجها البرنامج في الثانية
        processing_fps = (
            read_frames / processing_time
            if processing_time > 0
            else 0
        )

        # طباعة النتائج في Terminal
        print("Total frames read:", read_frames)
        print("Total frames saved:", saved_frames)
        print(
            "Processing time:",
            round(processing_time, 2),
            "seconds"
        )
        print("Processing FPS:", round(processing_fps, 2))

        # ----------------------------------------------------
        # Step 13: Save Processing Statistics to CSV
        # حفظ النتائج في ملف CSV
        # ----------------------------------------------------

        # تحديد مسار ملف الإحصائيات
        csv_path = output_folder / "processing_stats.csv"

        # فتح ملف CSV للكتابة
        with open(csv_path, "w", newline="") as file:

            # إنشاء CSV writer
            writer = csv.writer(file)

            # كتابة أسماء الأعمدة
            writer.writerow(["Metric", "Value"])

            # كتابة الإحصائيات
            writer.writerow([
                "Reported Frame Count",
                reported_frame_count
            ])
            writer.writerow(["Frames Read", read_frames])
            writer.writerow(["Frames Saved", saved_frames])
            writer.writerow([
                "Processing Time",
                round(processing_time, 2)
            ])
            writer.writerow([
                "Processing FPS",
                round(processing_fps, 2)
            ])

        # إرجاع عدد الصور المحفوظة إلى cli.py
        return saved_frames

    finally:
        # إغلاق الفيديو وتحرير الموارد في جميع الحالات
        video.release()
