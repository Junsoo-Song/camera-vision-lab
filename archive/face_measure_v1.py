"""
face_measure.py - 얼굴 비율 측정 + 관상 풀이 (재미용)

※ 재미용입니다. 얼굴 생김새로 성격이나 운을 예측한다는 과학적 근거는 없습니다.
※ 영상과 얼굴 사진은 저장하지 않습니다. s 키를 누르면 측정 수치와 풀이 문장만 텍스트로 저장합니다.

실행:
    python face_measure.py              # 카메라 자동 탐색
    python face_measure.py --cam 1      # 카메라 번호 지정
키:
    q 종료 / r 다시 측정 / s 결과 텍스트 저장 (face_results 폴더)
"""
import os
import sys
import math
import time
import argparse
import datetime
import statistics
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ===================== 설정 =====================
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "face_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
RESULT_DIR = os.path.join(HERE, "face_results")

# 측정 조건 (초기값, 너무 엄격하거나 느슨하면 조정)
CHECK = {
    "center_tol": 0.10,       # 얼굴 중심이 화면 중심에서 벗어나도 되는 비율
    "size_min": 0.35,         # 화면 폭 대비 얼굴 폭 최소
    "size_max": 0.50,         # 화면 폭 대비 얼굴 폭 최대
    "yaw_max": 5.0,           # 좌우 회전 허용 각도
    "pitch_max": 5.0,         # 상하 각도 허용
    "roll_max": 3.0,          # 고개 기울기 허용
    "smile_max": 0.20,        # 웃음 점수 최대
    "jaw_open_max": 0.20,     # 입 벌림 점수 최대
    "blink_max": 0.40,        # 눈 감음 점수 최대
    "bright_min": 80,         # 얼굴 평균 밝기 최소
    "bright_max": 200,        # 얼굴 평균 밝기 최대
    "bright_diff_max": 20,    # 얼굴 좌우 밝기 차이 최대
}
HOLD_SEC = 1.0                # 조건 통과가 이 시간 이상 유지되면 측정 시작
SAMPLES = 30                  # 측정 프레임 수 (중앙값 사용)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]
PANEL_W = 520
MIN_H = 720

# MediaPipe Face Landmarker 랜드마크 번호 (478개 중 사용 지점)
LM = {
    "top": 10, "chin": 152,                 # 이마 윗부분(머리카락선 아님), 턱끝
    "cheek_a": 234, "cheek_b": 454,         # 얼굴 양옆
    "jaw_a": 172, "jaw_b": 397,             # 턱 모서리
    "glabella": 9, "nasion": 168,           # 미간, 콧대 시작
    "nose_tip": 1, "subnasale": 2,          # 코끝, 코 밑
    "iris_a": 468, "iris_b": 473,           # 눈동자 중심
    "eye_a1": 33, "eye_a2": 133,            # 한쪽 눈 바깥/안쪽 끝
    "eye_b1": 362, "eye_b2": 263,           # 다른 쪽 눈 안쪽/바깥 끝
    "brow_a": 105, "lid_a": 159,            # 눈썹 중간, 윗눈꺼풀
    "brow_b": 334, "lid_b": 386,
    "ala_a": 129, "ala_b": 358,             # 콧볼
    "mouth_a": 61, "mouth_b": 291,          # 입꼬리
    "lip_top": 0, "lip_bottom": 17,         # 윗입술 위, 아랫입술 아래
}

# 관상 풀이 규칙 (재미용, 기준값은 초기값)
# (값이 이 값보다 작으면, 이름, 풀이)
RULES = {
    "face_ratio": ("얼굴형 (세로/가로)", [
        (1.10, "넓은 얼굴형", "포용력이 넓고 사람을 편하게 해 주는 상으로 봅니다."),
        (1.25, "균형 잡힌 얼굴형", "치우침 없이 안정적이라 무난하게 신뢰를 얻는 상으로 봅니다."),
        (math.inf, "긴 얼굴형", "차분하고 생각이 깊어 계획을 세워 움직이는 상으로 봅니다."),
    ]),
    "jaw_ratio": ("턱선 (턱 폭/얼굴 폭)", [
        (0.75, "갸름한 턱", "감각이 섬세하고 변화에 빠르게 적응하는 상으로 봅니다."),
        (0.85, "보통 턱선", "유연함과 끈기를 함께 갖춘 상으로 봅니다."),
        (math.inf, "각진 턱", "의지가 굳어 한번 정한 일은 끝까지 해내는 상으로 봅니다."),
    ]),
    "mid_lower": ("중정/하정 (미간~코밑 / 코밑~턱)", [
        (0.90, "하정이 긴 편", "하정은 말년운을 본다고 합니다. 갈수록 기반이 단단해지는 상으로 봅니다."),
        (1.10, "중정과 하정이 고름", "중년과 말년의 운이 고르게 이어지는 상으로 봅니다."),
        (math.inf, "중정이 긴 편", "중정은 중년운과 실행력을 본다고 합니다. 한창때 크게 일을 벌이는 상으로 봅니다."),
    ]),
    "eye_gap": ("눈 사이 (눈 사이 거리/눈 길이)", [
        (0.90, "눈 사이가 좁은 편", "집중력이 좋아 한 가지를 깊게 파고드는 상으로 봅니다."),
        (1.10, "눈 사이 표준", "균형 감각이 좋은 상으로 봅니다."),
        (math.inf, "눈 사이가 넓은 편", "마음이 너그럽고 시야가 넓은 상으로 봅니다."),
    ]),
    "eye_tilt": ("눈꼬리 각도 (도)", [
        (-2.0, "눈꼬리가 내려간 편", "온화하고 사람을 잘 챙기는 상으로 봅니다."),
        (4.0, "눈꼬리가 수평에 가까움", "감정 기복이 적고 침착한 상으로 봅니다."),
        (math.inf, "눈꼬리가 올라간 편", "결단이 빠르고 적극적인 상으로 봅니다."),
    ]),
    "brow_gap": ("눈썹~눈 거리 (/눈동자 간격)", [
        (0.25, "눈썹과 눈이 가까운 편", "추진력이 좋고 결정이 빠른 상으로 봅니다."),
        (0.35, "눈썹~눈 간격 표준", "생각과 행동의 균형이 잡힌 상으로 봅니다."),
        (math.inf, "눈썹과 눈이 먼 편", "여유롭고 대인관계가 너그러운 상으로 봅니다."),
    ]),
    "nose_len": ("코 길이 (/얼굴 길이)", [
        (0.27, "짧은 코", "친화력이 좋고 분위기를 밝게 만드는 상으로 봅니다."),
        (0.32, "보통 코", "자존심과 실속을 고루 갖춘 상으로 봅니다."),
        (math.inf, "긴 코", "책임감과 자존심이 강한 상으로 봅니다."),
    ]),
    "nose_width": ("콧볼 폭 (/눈 사이 거리)", [
        (0.95, "좁은 콧볼", "꼼꼼하게 재물을 관리하는 상으로 봅니다."),
        (1.15, "보통 콧볼", "재물이 무난하게 들어오는 상으로 봅니다."),
        (math.inf, "넓은 콧볼", "관상에서는 콧볼이 넓으면 재물을 모으는 힘이 크다고 봅니다."),
    ]),
    "mouth_width": ("입 폭 (/눈동자 간격)", [
        (0.75, "작은 입", "말을 아끼고 신중한 상으로 봅니다."),
        (0.90, "보통 입", "표현과 절제가 균형 잡힌 상으로 봅니다."),
        (math.inf, "큰 입", "활달하고 사람을 이끄는 힘이 있는 상으로 봅니다."),
    ]),
    "lip_ratio": ("입술 두께 (/입 폭)", [
        (0.30, "얇은 입술", "말솜씨가 좋고 이성적인 상으로 봅니다."),
        (0.42, "보통 입술", "정과 이성이 균형 잡힌 상으로 봅니다."),
        (math.inf, "도톰한 입술", "정이 많고 잘 베푸는 상으로 봅니다."),
    ]),
}
DISCLAIMER = "※ 재미용입니다. 얼굴 생김새로 성격·운을 예측하는 과학적 근거는 없습니다."
# ================================================


# ---------------- 공통 ----------------
def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    print("경고: 한글 글꼴을 찾지 못했습니다. 화면 글자가 깨질 수 있습니다.")
    return ImageFont.load_default()


def open_camera(cam, max_index=5):
    """cam이 "auto"면 0~max_index-1번을 차례로 열어 영상이 읽히는 첫 카메라를 사용."""
    if cam != "auto":
        cap = cv2.VideoCapture(cam)
        return (cap, cam) if cap.isOpened() else (None, None)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap, i
        cap.release()
    return None, None


def load_landmarker():
    if not os.path.exists(MODEL):
        print(f"얼굴 모델 다운로드: {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def norm_angle(a):
    """각도를 -90~90 범위로 정규화 (행렬 좌표계 차이 보정)."""
    while a > 90:
        a -= 180
    while a < -90:
        a += 180
    return a


# ---------------- 측정 ----------------
def head_pose(matrix):
    """얼굴 변환 행렬에서 (yaw, pitch) 각도 추정. 실패 시 None."""
    try:
        R = np.asarray(matrix)[:3, :3]
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        return norm_angle(yaw), norm_angle(pitch)
    except Exception:
        return None


def rotate(points, angle_deg, center):
    """roll 보정: 모든 점을 center 기준으로 -angle 회전."""
    a = math.radians(-angle_deg)
    c, s = math.cos(a), math.sin(a)
    cx, cy = center
    return {k: (cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c)
            for k, (x, y) in points.items()}


def compute_metrics(p):
    """p: LM 이름 → 픽셀 좌표 (roll 보정된 좌표). 관상용 비율 계산."""
    ipd = dist(p["iris_a"], p["iris_b"])
    face_w = dist(p["cheek_a"], p["cheek_b"])
    face_h = dist(p["top"], p["chin"])
    center_x = (p["cheek_a"][0] + p["cheek_b"][0]) / 2

    # 눈 길이와 눈꼬리 각도 (바깥쪽 끝 = 얼굴 중심에서 먼 점)
    tilts, eye_lens = [], []
    for e1, e2 in [("eye_a1", "eye_a2"), ("eye_b1", "eye_b2")]:
        a, b = p[e1], p[e2]
        outer, inner = (a, b) if abs(a[0] - center_x) > abs(b[0] - center_x) else (b, a)
        eye_lens.append(dist(outer, inner))
        tilts.append(math.degrees(math.atan2(inner[1] - outer[1], abs(outer[0] - inner[0]))))
    eye_len = sum(eye_lens) / 2
    inner_gap = dist(p["eye_a2"], p["eye_b1"])

    middle = dist(p["glabella"], p["subnasale"])
    lower = dist(p["subnasale"], p["chin"])
    mouth_w = dist(p["mouth_a"], p["mouth_b"])

    return {
        "face_ratio": face_h / face_w,
        "jaw_ratio": dist(p["jaw_a"], p["jaw_b"]) / face_w,
        "mid_lower": middle / lower,
        "eye_gap": inner_gap / eye_len,
        "eye_tilt": sum(tilts) / 2,
        "brow_gap": (dist(p["brow_a"], p["lid_a"]) + dist(p["brow_b"], p["lid_b"])) / 2 / ipd,
        "nose_len": dist(p["nasion"], p["subnasale"]) / face_h,
        "nose_width": dist(p["ala_a"], p["ala_b"]) / inner_gap,
        "mouth_width": mouth_w / ipd,
        "lip_ratio": dist(p["lip_top"], p["lip_bottom"]) / mouth_w,
    }


def evaluate(frame, res):
    """측정 조건 점검. 반환: (checks, points, metrics)
    checks: [(항목, 통과여부, 값 문자열, 안내 문구)]"""
    H, W = frame.shape[:2]
    if not res.face_landmarks:
        return [("얼굴", False, "-", "얼굴이 보이지 않습니다. 가이드 안에 얼굴을 넣어주세요.")], None, None

    lms = res.face_landmarks[0]
    pts = {k: (lms[i].x * W, lms[i].y * H) for k, i in LM.items()}
    checks = []

    # 위치
    cx = (pts["cheek_a"][0] + pts["cheek_b"][0]) / 2
    cy = (pts["top"][1] + pts["chin"][1]) / 2
    dx, dy = (cx - W / 2) / W, (cy - H / 2) / H
    tol = CHECK["center_tol"]
    msg = ""
    if dx < -tol:
        msg = "오른쪽으로 조금 이동하세요."
    elif dx > tol:
        msg = "왼쪽으로 조금 이동하세요."
    elif dy < -tol:
        msg = "얼굴을 조금 아래로 내리세요."
    elif dy > tol:
        msg = "얼굴을 조금 위로 올리세요."
    checks.append(("위치", not msg, f"x{dx:+.2f} y{dy:+.2f}", msg))

    # 거리
    size = dist(pts["cheek_a"], pts["cheek_b"]) / W
    msg = ("조금 가까이 오세요." if size < CHECK["size_min"]
           else "조금 뒤로 가세요." if size > CHECK["size_max"] else "")
    checks.append(("거리", not msg, f"{size:.2f}", msg))

    # 기울기 (두 눈동자를 잇는 선)
    a, b = sorted([pts["iris_a"], pts["iris_b"]])
    roll = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    ok = abs(roll) <= CHECK["roll_max"]
    checks.append(("기울기", ok, f"{roll:+.1f}°", "" if ok else "고개를 바로 세우세요."))

    # 좌우 회전 / 상하 각도
    pose = head_pose(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    if pose:
        yaw, pitch = pose
        ok = abs(yaw) <= CHECK["yaw_max"]
        checks.append(("좌우 회전", ok, f"{yaw:+.1f}°", "" if ok else "정면을 똑바로 보세요."))
        ok = abs(pitch) <= CHECK["pitch_max"]
        checks.append(("상하 각도", ok, f"{pitch:+.1f}°", "" if ok else "턱 높이를 조절해 카메라를 정면으로 보세요."))
    else:
        checks.append(("좌우/상하", True, "측정 불가", ""))

    # 표정 / 눈
    bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    smile = max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0))
    jaw_open = bs.get("jawOpen", 0)
    blink = max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0))
    ok = smile <= CHECK["smile_max"] and jaw_open <= CHECK["jaw_open_max"]
    checks.append(("표정", ok, f"웃음{smile:.2f} 입{jaw_open:.2f}", "" if ok else "무표정으로 입을 다물어 주세요."))
    ok = blink <= CHECK["blink_max"]
    checks.append(("눈", ok, f"{blink:.2f}", "" if ok else "눈을 편하게 떠 주세요."))

    # 조명
    xs = [x for x, _ in pts.values()]
    ys = [y for _, y in pts.values()]
    x0, x1 = max(int(min(xs)), 0), min(int(max(xs)), W)
    y0, y1 = max(int(min(ys)), 0), min(int(max(ys)), H)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[y0:y1, x0:x1]
    if roi.size > 0:
        mid = roi.shape[1] // 2
        bright = float(roi.mean())
        diff = abs(float(roi[:, :mid].mean()) - float(roi[:, mid:].mean())) if mid > 0 else 0.0
        if bright < CHECK["bright_min"]:
            msg = "얼굴이 어둡습니다. 조명을 밝게 해 주세요."
        elif bright > CHECK["bright_max"]:
            msg = "얼굴이 너무 밝습니다. 강한 빛을 피해 주세요."
        elif diff > CHECK["bright_diff_max"]:
            msg = "빛이 한쪽에서만 비칩니다. 정면 조명이 좋습니다."
        else:
            msg = ""
        checks.append(("조명", not msg, f"{bright:.0f} 차이{diff:.0f}", msg))

    rotated = rotate(pts, roll, (cx, cy))
    return checks, pts, compute_metrics(rotated)


def interpret(key, value):
    title, bins = RULES[key]
    for upper, label, text in bins:
        if value < upper:
            return title, label, text
    return title, bins[-1][1], bins[-1][2]


def summarize(samples):
    keys = samples[0].keys()
    out, cvs = {}, []
    for k in keys:
        vals = [s[k] for s in samples]
        med = statistics.median(vals)
        sd = statistics.pstdev(vals)
        out[k] = (med, sd)
        if k != "eye_tilt" and med:
            cvs.append(sd / abs(med))
    mean_cv = sum(cvs) / len(cvs) if cvs else 1.0
    stability = "높음" if mean_cv < 0.02 else "보통" if mean_cv < 0.05 else "낮음"
    return out, stability, mean_cv


def result_lines(summary, stability, mean_cv):
    lines = [f"측정 안정도: {stability} (평균 변동 {mean_cv * 100:.1f}%)", ""]
    for k, (med, _) in summary.items():
        title, label, text = interpret(k, med)
        lines.append(f"■ {title}: {med:.2f} → {label}")
        lines.append(f"   {text}")
    lines += ["", "※ 이마는 머리카락선을 잡지 못해 상정(이마)은 풀이에서 뺐습니다.", DISCLAIMER]
    return lines


def save_result(lines):
    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, f"face_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ---------------- 화면 ----------------
def wrap(draw, text, font, width):
    out, line = [], ""
    for ch in text:
        if draw.textlength(line + ch, font=font) > width:
            out.append(line)
            line = "   " + ch if text.startswith("   ") else ch
        else:
            line += ch
    out.append(line)
    return out


def render(frame, state, checks, pts, progress, lines, notice, fonts):
    H, W = frame.shape[:2]
    canvas_h = max(H, MIN_H)
    canvas = np.full((canvas_h, W + PANEL_W, 3), 30, np.uint8)
    view = frame.copy()

    # 가이드 타원
    all_ok = bool(checks) and all(c[1] for c in checks)
    color = (0, 220, 0) if all_ok else (0, 200, 255)
    axis_w = int(W * (CHECK["size_min"] + CHECK["size_max"]) / 4)
    cv2.ellipse(view, (W // 2, H // 2), (axis_w, int(axis_w * 1.35)), 0, 0, 360, color, 2)
    cv2.line(view, (W // 2 - 10, H // 2), (W // 2 + 10, H // 2), color, 1)
    cv2.line(view, (W // 2, H // 2 - 10), (W // 2, H // 2 + 10), color, 1)
    if pts:
        for k in ("iris_a", "iris_b", "nose_tip", "chin", "top", "mouth_a", "mouth_b", "cheek_a", "cheek_b"):
            cv2.circle(view, (int(pts[k][0]), int(pts[k][1])), 3, (255, 0, 255), -1)
    if state == "MEASURE":
        cv2.rectangle(view, (10, H - 20), (10 + int((W - 20) * progress), H - 10), (0, 220, 0), -1)
        cv2.rectangle(view, (10, H - 20), (W - 10, H - 10), (255, 255, 255), 1)
    canvas[:H, :W] = view

    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    big, mid, small = fonts
    x0, y = W + 15, 12
    tw = PANEL_W - 30

    if state == "RESULT":
        d.text((x0, y), "관상 풀이 결과 (재미용)", font=big, fill=(255, 230, 120))
        y += 34
        for line in lines:
            for seg in wrap(d, line, small, tw):
                d.text((x0, y), seg, font=small, fill=(235, 235, 235))
                y += 19
        d.text((x0, canvas_h - 28), "r 다시 측정  ·  s 결과 저장  ·  q 종료", font=mid, fill=(150, 200, 255))
    else:
        title = "측정 중... 그대로 유지하세요" if state == "MEASURE" else "얼굴을 가이드에 맞춰 주세요"
        d.text((x0, y), title, font=big, fill=(255, 230, 120))
        y += 40
        for name, ok, val, _ in checks:
            d.text((x0, y), ("● " if ok else "○ ") + name, font=mid, fill=(120, 230, 120) if ok else (255, 120, 120))
            d.text((x0 + 170, y), val, font=mid, fill=(200, 200, 200))
            y += 26
        y += 10
        msgs = [c[3] for c in checks if c[3]]
        if notice:
            msgs.insert(0, notice)
        for m in msgs[:3]:
            for seg in wrap(d, "→ " + m, mid, tw):
                d.text((x0, y), seg, font=mid, fill=(255, 210, 120))
                y += 24
        tips = ["· 카메라는 눈높이에, 정면 조명이 좋습니다.",
                "· 안경·앞머리·마스크는 치워 주세요.",
                "· 모든 항목이 초록색(●)이면 1초 뒤 자동 측정합니다."]
        ty = canvas_h - 28 * len(tips) - 34
        for t in tips:
            d.text((x0, ty), t, font=small, fill=(170, 170, 170))
            ty += 28
        d.text((x0, canvas_h - 28), "q 종료", font=mid, fill=(150, 200, 255))
        # 영상 하단에 주 안내 문구
        if msgs:
            d.text((15, H - 55 if state != "MEASURE" else H - 60), msgs[0], font=big, fill=(255, 255, 0),
                   stroke_width=2, stroke_fill=(0, 0, 0))

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ---------------- 메인 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="auto", help='"auto" 또는 카메라 번호')
    args = ap.parse_args()
    cam = int(args.cam) if args.cam.isdigit() else args.cam

    fonts = (load_font(24), load_font(18), load_font(15))
    landmarker = load_landmarker()
    cap, idx = open_camera(cam)
    if cap is None:
        landmarker.close()
        raise SystemExit("사용 가능한 카메라를 찾지 못했습니다.")
    print(f"카메라 {idx} 사용")

    state, ok_since, samples = "GUIDE", None, []
    lines, notice, notice_until = [], "", 0.0
    last_ts = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break
            frame = cv2.flip(frame, 1)   # 거울처럼 표시

            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            checks, pts, metrics = evaluate(frame, res)
            all_ok = all(c[1] for c in checks)
            now = time.time()

            if state == "GUIDE":
                if all_ok:
                    ok_since = ok_since or now
                    if now - ok_since >= HOLD_SEC:
                        state, samples = "MEASURE", []
                else:
                    ok_since = None
            elif state == "MEASURE":
                if not all_ok:
                    state, ok_since, samples = "GUIDE", None, []
                    notice, notice_until = "조건이 바뀌어 처음부터 다시 측정합니다.", now + 2
                else:
                    samples.append(metrics)
                    if len(samples) >= SAMPLES:
                        summary, stability, mean_cv = summarize(samples)
                        lines = result_lines(summary, stability, mean_cv)
                        print("\n".join(lines))
                        state = "RESULT"

            if now > notice_until:
                notice = ""
            out = render(frame, state, checks, pts, len(samples) / SAMPLES, lines, notice, fonts)
            cv2.imshow("face measure (fun)", out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and state == "RESULT":
                state, ok_since, samples = "GUIDE", None, []
            if key == ord("s") and state == "RESULT":
                path = save_result(lines)
                print(f"저장: {path}")
                lines = lines + [f"저장됨: {os.path.basename(path)}"]
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
