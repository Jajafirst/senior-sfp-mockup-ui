from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import cv2
import mediapipe as mp
import numpy as np
import shutil
import os
import uuid
from collections import defaultdict
import logic
import subprocess
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

app = FastAPI()

# ================= SETTINGS (BALANCED PRO) =================
LANDMARK_ALPHA = 0.75
ANGLE_ALPHA = 0.80
GLOBAL_LANDMARK_ALPHA = 0.75
OUTPUT_FPS_SCALE = 0.5  # slower video but still smooth

# ---------------- CORS ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Paths ----------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker.task")

# ---------------- MediaPipe (PRO SETTINGS) ----------------
base_options = BaseOptions(model_asset_path=MODEL_PATH)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.4,
    min_pose_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)

pose_detector = vision.PoseLandmarker.create_from_options(options)
print("✅ MediaPipe Tasks Pose initialized")

# ---------------- Skeleton connections ----------------
POSE_CONNECTIONS = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 12),
    (23, 24),
    (11, 23), (12, 24),
    (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
]

# =========================================================
# 🔥 SMOOTHING HELPERS
# =========================================================

def smooth_value(new, old, alpha):
    if old is None:
        return new
    return old * alpha + new * (1 - alpha)


# =========================================================
# 🎯 HUD
# =========================================================

def check_range(angle, low, high):
    return low <= angle <= high


def draw_hud(frame, angles):
    ranges = {
        "knee": (140, 155),
        "hip": (70, 100),
        "elbow": (150, 170),
        "ankle": (95, 120),
        "back": (35, 55),
    }

    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (520, 170), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    x, y = 40, 55

    for name, value in angles.items():
        low, high = ranges[name]
        ok = check_range(value, low, high)
        color = (0, 255, 0) if ok else (0, 0, 255)

        cv2.putText(
            frame,
            f"{name.upper()}: {value:.1f}°",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 24


def draw_angle(frame, text, point, color=(0, 255, 255)):
    x, y = int(point[0]), int(point[1])
    cv2.putText(
        frame,
        text,
        (x + 10, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


# =========================================================
# ================= API =================
# =========================================================

@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    temp_path = os.path.join(BASE_DIR, f"temp_{uuid.uuid4().hex}.mp4")
    output_name = f"output_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(BASE_DIR, output_name)

    try:
        # ---------- Save upload ----------
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Cannot open video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        output_fps = max(15, fps * OUTPUT_FPS_SCALE)

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, output_fps, (W, H))

        valid_frames = 0
        tip_counts = defaultdict(int)
        angle_sums = {k: 0 for k in ["knee","hip","elbow","ankle","back"]}
        prev_angles = {k: None for k in angle_sums.keys()}
        prev_landmarks = None
        last_timestamp = 0

        # ================= LOOP =================
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= last_timestamp:
                timestamp_ms = last_timestamp + 1
            last_timestamp = timestamp_ms

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            results = pose_detector.detect_for_video(mp_image, timestamp_ms)

            if results.pose_landmarks:
                lm = results.pose_landmarks[0]

                current_landmarks = np.array([[p.x * W, p.y * H] for p in lm])

                if prev_landmarks is None:
                    smoothed_landmarks = current_landmarks
                else:
                    smoothed_landmarks = (
                        prev_landmarks * GLOBAL_LANDMARK_ALPHA
                        + current_landmarks * (1 - GLOBAL_LANDMARK_ALPHA)
                    )
                prev_landmarks = smoothed_landmarks

                for a, b in POSE_CONNECTIONS:
                    x1, y1 = smoothed_landmarks[a].astype(int)
                    x2, y2 = smoothed_landmarks[b].astype(int)
                    cv2.line(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                shldr = smoothed_landmarks[12]
                hip   = smoothed_landmarks[24]
                knee  = smoothed_landmarks[26]
                ankle = smoothed_landmarks[28]
                elbow = smoothed_landmarks[14]
                wrist = smoothed_landmarks[16]
                foot  = smoothed_landmarks[32]

                raw_k = logic.inner_angle(hip, knee, ankle)
                raw_h = logic.inner_angle(shldr, hip, knee)
                raw_e = logic.inner_angle(shldr, elbow, wrist)
                raw_a = logic.inner_angle(knee, ankle, foot)
                raw_b = logic.back_angle_correct(hip, shldr)

                k_ang = smooth_value(raw_k, prev_angles["knee"], ANGLE_ALPHA)
                h_ang = smooth_value(raw_h, prev_angles["hip"], ANGLE_ALPHA)
                e_ang = smooth_value(raw_e, prev_angles["elbow"], ANGLE_ALPHA)
                a_ang = smooth_value(raw_a, prev_angles["ankle"], ANGLE_ALPHA)
                b_ang = smooth_value(raw_b, prev_angles["back"], ANGLE_ALPHA)

                prev_angles.update({
                    "knee": k_ang,
                    "hip": h_ang,
                    "elbow": e_ang,
                    "ankle": a_ang,
                    "back": b_ang,
                })

                draw_hud(frame, prev_angles)

                suggestions = logic.get_bike_suggestions(
                    k_ang, h_ang, e_ang, a_ang, b_ang
                )

                valid_frames += 1
                for k in angle_sums:
                    angle_sums[k] += prev_angles[k]

                for tip in suggestions:
                    if "within recommended range" not in tip:
                        tip_counts[tip] += 1

            out.write(frame)

        cap.release()
        out.release()

        converted_path = output_path.replace(".mp4", "_h264.mp4")

        subprocess.run([
            "ffmpeg", "-y",
            "-i", output_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            converted_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        output_name = os.path.basename(converted_path)
        output_path = converted_path

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    if valid_frames == 0:
        return {
            "angles": None,
            "suggestions": ["No rider detected."],
            "frames_analyzed": 0,
        }

    avg_angles = {k: round(v / valid_frames, 1) for k, v in angle_sums.items()}

    final_tips = [
        tip for tip, count in tip_counts.items()
        if (count / valid_frames) >= 0.3
    ]

    return {
        "angles": avg_angles,
        "suggestions": final_tips or ["No consistent issues detected."],
        "frames_analyzed": valid_frames,
        "video_url": f"http://127.0.0.1:8000/video/{output_name}",
    }


@app.get("/video/{filename}")
def get_video(filename: str):
    file_path = os.path.join(BASE_DIR, filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(
        file_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)