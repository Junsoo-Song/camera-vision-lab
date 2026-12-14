"""
face_measure.py - 얼굴 비율 측정 + 관상 풀이 (재미용) v4.1

v4.1 변경: 오형 경계 표기 정리, 재물운 기준 근처 조건에 측정값·기준·충족 여부 표시

v4 변경 (v3 대비, 10회 측정 결과 반영):
  1. 눈꼬리 각도 기준: 한국인 계측 평균(약 8.4°)에 맞춰 재설정 (기존 4° 기준은 거의 모두 '올라감')
  2. 눈 사이 기준: 한국인 내안각간 거리·검열 길이 자료에 맞춰 재설정 (기존 1.1 기준은 거의 모두 '넓음')
  3. 하관 길이 기준: 삼정이 고를 때의 기하학적 값(약 0.38)을 중심으로 재계산
  4. 표정 체크에 '입술 힘' 추가 (입술 두께 측정값 튐 방지)
  5. 오형도 기준선 근처면 (경계)와 가까운 형 표시
  6. 좌우 회전 허용 5° → 3° (좌우 대칭도 흔들림 감소)
  7. 계측 자료로 기준을 확인하지 못한 항목은 결과에 '·미보정' 표시

v3 변경 (v2 대비):
  1. 경계값 표시: 기준선 ±3% (각도는 ±0.5°) 안의 값은 "(경계)" 표시
  2. 턱 길이 → 하관 길이(코밑~턱끝/얼굴 길이): 입 모양 영향 제거
  3. 혼합형이면 가장 가까운 형을 "혼합형(목형 경향)"처럼 표시
  4. 여러 회 합산: s로 저장할 때 측정값 JSON도 함께 저장,
     --combine 옵션으로 face_results 폴더의 결과를 중앙값으로 합산
     (v2에서 저장한 txt 결과도 읽음)

v2 기능:
  - 오형(목·화·토·금·수) 얼굴형 분류
  - 삼정: 결과 화면에서 머리카락선을 클릭하면 상정(이마)까지 계산
  - 오관 세부: 눈썹 길이, 눈 크기, 코 크기, 입꼬리 방향 (귀는 측정 불가로 표시)
  - 궁·부위: 명궁(인당) 폭, 전택궁, 인중, 턱(북악)
  - 오악 균형: 좌우 대칭도
  - 재물운 종합: 『내 관상은 내가 본다』 재물 금전운 설명(코·턱·눈썹 조건)을 참고한 점수
  - 결과 화면에 12궁 대략 위치 표시
  - 결과가 길면 n 키로 페이지 넘김

※ 재미용입니다. 얼굴 생김새로 성격이나 운을 예측한다는 과학적 근거는 없습니다.
※ 영상과 얼굴 사진은 저장하지 않습니다. s 키를 누르면 수치와 풀이 문장만 텍스트로 저장합니다.

실행:
    python face_measure.py              # 카메라 자동 탐색
    python face_measure.py --cam 1      # 카메라 번호 지정
    python face_measure.py --combine    # face_results 폴더의 저장 결과 합산
    python face_measure.py --combine face_results\a.json face_results\b.txt   # 파일 지정
키:
    q 종료 / r 다시 측정 / s 결과 저장 / n 다음 페이지 / g 12궁 표시 켜기·끄기
    결과 화면에서 이마 위 머리카락선을 마우스로 클릭 → 상정 포함 삼정 계산
"""
import os
import sys
import math
import time
import argparse
import glob
import json
import re
from collections import Counter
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

# 측정 조건 (초기값)
CHECK = {
    "center_tol": 0.10, "size_min": 0.35, "size_max": 0.50,
    "yaw_max": 3.0, "pitch_max": 5.0, "roll_max": 3.0,
    "smile_max": 0.20, "jaw_open_max": 0.20, "blink_max": 0.40,
    "press_max": 0.35,        # 입술에 힘 줌(누름·말아 넣음) 점수 최대
    "bright_min": 80, "bright_max": 200, "bright_diff_max": 20,
}
HOLD_SEC = 1.0
UNCALIBRATED = {"brow_len", "eye_open", "nose_len", "nose_width", "nose_size", "mouth_width",
                "lip_ratio", "indang", "brow_gap", "philtrum", "jaw_ratio"}
BORDER_REL = 0.03                     # 기준선 ±3% 이내면 "(경계)"
BORDER_ABS = 0.5                      # 각도 항목은 ±0.5°
ANGLE_KEYS = {"eye_tilt", "mouth_corner"}
# v2 txt 결과를 읽을 때 쓰는 제목 → 항목 (v2와 제목이 같은 항목만)
LEGACY_EXCLUDE = {"chin_len"}         # v2의 '턱 길이'는 계산 방식이 달라 합산에서 제외
SAMPLES = 30

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]
PANEL_W = 560
MIN_H = 720

# MediaPipe Face Landmarker 랜드마크 번호
LM = {
    "top": 10, "chin": 152,
    "cheek_a": 234, "cheek_b": 454,          # 얼굴 양옆 (광대 높이)
    "jaw_a": 172, "jaw_b": 397,              # 턱 모서리
    "fh_a": 54, "fh_b": 284,                 # 이마 양옆 위
    "glabella": 9, "nasion": 168, "bridge": 6,
    "nose_tip": 1, "subnasale": 2,
    "iris_a": 468, "iris_b": 473,
    "eye_a_out": 33, "eye_a_in": 133, "eye_a_up": 159, "eye_a_low": 145,
    "eye_b_in": 362, "eye_b_out": 263, "eye_b_up": 386, "eye_b_low": 374,
    "brow_a_out": 46, "brow_a_in": 55, "brow_a_mid": 105,
    "brow_b_out": 276, "brow_b_in": 285, "brow_b_mid": 334,
    "ala_a": 129, "ala_b": 358,
    "mouth_a": 61, "mouth_b": 291,
    "lip_top": 0, "lip_bottom": 17, "lip_in_up": 13, "lip_in_low": 14,
}
SYM_PAIRS = [("eye_a_out", "eye_b_out"), ("eye_a_in", "eye_b_in"), ("mouth_a", "mouth_b"),
             ("cheek_a", "cheek_b"), ("jaw_a", "jaw_b"), ("ala_a", "ala_b"),
             ("brow_a_mid", "brow_b_mid"), ("brow_a_out", "brow_b_out")]
MIDLINE = ["top", "glabella", "nasion", "nose_tip", "subnasale", "lip_top", "lip_bottom", "chin"]

# ---------- 풀이 규칙 (재미용, 기준값은 모두 초기 추정값) ----------
# 항목: (제목, [(이 값 미만이면, 이름, 풀이), ...])
RULES = {
    # 오관 - 눈썹 (형제궁)
    "brow_len": ("눈썹 길이 (눈썹/눈 길이)", [
        (1.10, "눈 길이와 비슷하거나 짧은 눈썹", "시원시원하고 정의감이 강한 편으로 봅니다."),
        (1.35, "눈보다 조금 긴 눈썹", "관운과 대인관계가 무난한 상으로 봅니다."),
        (math.inf, "눈보다 넉넉히 긴 눈썹", "눈썹이 눈보다 길면 관운이 좋고 아량이 넓다고 봅니다."),
    ]),
    # 오관 - 눈
    # 한국인 내안각간 거리(약 35~40mm)와 검열 길이(약 25mm) 자료 기준
    "eye_gap": ("눈 사이 (눈 사이 거리/눈 길이)", [
        (1.30, "눈 사이가 좁은 편", "집중력이 좋아 한 가지를 깊게 파고드는 상으로 봅니다."),
        (1.60, "눈 사이 표준", "균형 감각이 좋은 상으로 봅니다."),
        (math.inf, "눈 사이가 넓은 편", "마음이 너그럽고 시야가 넓은 상으로 봅니다."),
    ]),
    # 한국인 계측 평균 약 8.4° (표준편차 약 3.5°). 평균 ±1 표준편차 안팎을 '보통'으로 봄
    "eye_tilt": ("눈꼬리 각도 (도)", [
        (0.0, "눈꼬리가 내려간 편", "온화하고 사람을 잘 챙기는 상으로 봅니다."),
        (5.0, "눈꼬리가 완만한 편", "감정 기복이 적고 침착한 상으로 봅니다."),
        (12.0, "보통 눈꼬리", "온화함과 결단력이 균형 잡힌 상으로 봅니다."),
        (math.inf, "눈꼬리가 올라간 편", "결단이 빠르고 적극적인 상으로 봅니다."),
    ]),
    "eye_open": ("눈 크기 (눈 높이/눈 길이)", [
        (0.28, "가늘고 긴 눈", "관찰력이 좋고 속내를 쉽게 드러내지 않는 상으로 봅니다."),
        (0.38, "보통 눈", "감성과 이성이 균형 잡힌 상으로 봅니다."),
        (math.inf, "크고 시원한 눈", "감수성이 풍부하고 표현력이 좋은 상으로 봅니다."),
    ]),
    # 오관 - 코 (재백궁)
    "nose_len": ("코 길이 (/얼굴 길이)", [
        (0.27, "짧은 코", "친화력이 좋고 분위기를 밝게 만드는 상으로 봅니다."),
        (0.32, "보통 코", "자존심과 실속을 고루 갖춘 상으로 봅니다."),
        (math.inf, "긴 코", "책임감과 자존심이 강한 상으로 봅니다."),
    ]),
    "nose_width": ("콧볼 폭 (/눈 사이 거리)", [
        (0.95, "좁은 콧볼", "꼼꼼하게 재물을 관리하는 상으로 봅니다."),
        (1.15, "보통 콧볼", "재물이 무난하게 들어오는 상으로 봅니다."),
        (math.inf, "넓은 콧볼", "콧볼이 넓으면 재물을 모으는 힘이 크다고 봅니다."),
    ]),
    "nose_size": ("코 크기 (콧볼 폭/얼굴 폭)", [
        (0.22, "아담한 코", "섬세하고 실리를 챙기는 상으로 봅니다."),
        (0.28, "얼굴에 어울리는 코", "재물의 흐름이 무난한 상으로 봅니다."),
        (math.inf, "얼굴에 비해 큰 코", "코가 얼굴에 비해 크면 자수성가형 재물운으로 봅니다."),
    ]),
    # 오관 - 입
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
    "mouth_corner": ("입꼬리 방향 (도, +는 올라감)", [
        (-3.0, "입꼬리가 내려간 편", "진지하고 신중한 상입니다. 자주 웃는 습관이 개운법으로 꼽힙니다."),
        (3.0, "입꼬리가 수평", "감정 표현이 담백하고 안정적인 상으로 봅니다."),
        (math.inf, "입꼬리가 올라간 편", "입꼬리가 올라가면 복을 부르는 상으로 봅니다."),
    ]),
    # 궁·부위
    "indang": ("명궁(인당) 폭 (눈썹 사이/눈 길이)", [
        (0.55, "좁은 인당", "신중하고 꼼꼼한 상으로 봅니다."),
        (0.85, "보통 인당", "생각과 판단이 균형 잡힌 상으로 봅니다."),
        (math.inf, "넓은 인당", "인당이 넓으면 마음이 넉넉하고 머리가 좋다고 봅니다."),
    ]),
    "brow_gap": ("전택궁 (눈썹~눈 거리/눈동자 간격)", [
        (0.25, "눈썹과 눈이 가까운 편", "사람들과 두루 원만하고 오랜 인연이 많다고 봅니다."),
        (0.35, "전택궁 표준", "생각과 행동의 균형이 잡힌 상으로 봅니다."),
        (math.inf, "눈썹과 눈이 먼 편", "전택궁이 넓으면 대기만성형으로 봅니다."),
    ]),
    "philtrum": ("인중 길이 (/코밑~턱)", [
        (0.20, "짧은 인중", "재치가 있고 행동이 빠른 상으로 봅니다."),
        (0.28, "보통 인중", "자녀와 아랫사람 인연이 무난한 상으로 봅니다."),
        (math.inf, "긴 인중", "인중이 길면 아랫사람·자녀 복이 좋다고 봅니다."),
    ]),
    "jaw_ratio": ("턱 폭 (턱 모서리 폭/얼굴 폭)", [
        (0.75, "갸름한 턱", "감수성과 순발력이 뛰어난 상으로 봅니다."),
        (0.85, "보통 턱", "유연함과 끈기를 함께 갖춘 상으로 봅니다."),
        (math.inf, "넓은 턱", "턱(북악)이 넓으면 의지가 강하고 말년운·부하복이 좋다고 봅니다."),
    ]),
    "chin_len": ("하관 길이 (코밑~턱끝/얼굴 길이)", [
        # 삼정이 고를 때 약 0.38 (얼굴 길이 기준점이 이마 중간이라 1/3보다 큼)
        (0.34, "짧은 하관", "고정관념이 적고 유연하게 판단하는 상으로 봅니다."),
        (0.41, "보통 하관", "인내와 순발력이 균형 잡힌 상으로 봅니다."),
        (math.inf, "긴 하관", "끈기가 있고 말년이 든든한 상으로 봅니다."),
    ]),
    "asym": ("좌우 대칭 (차이/얼굴 폭)", [
        (0.02, "좌우 균형이 뛰어남", "오악과 오관이 고르게 자리 잡아 조화로운 관상으로 봅니다."),
        (0.04, "좌우 균형 양호", "전체 조화가 무난한 상으로 봅니다."),
        (math.inf, "좌우 차이가 있는 편", "개성이 뚜렷한 상입니다. 고개 각도 영향일 수 있으니 다시 측정해 보세요."),
    ]),
}

OHYEONG_TEXT = {
    "목형(木)": "얼굴이 긴 편입니다. 배우고 성장하려는 마음이 강한 대기만성형으로 봅니다.",
    "화형(火)": "이마 쪽이 넓고 턱이 좁은 편입니다. 열정과 표현력, 순발력이 뛰어난 상으로 봅니다.",
    "토형(土)": "얼굴이 넓고 하관이 두툼한 편입니다. 믿음직하고 현실 감각이 좋은 상으로 봅니다.",
    "금형(金)": "턱이 각진 네모형입니다. 원칙이 분명하고 결단력이 있는 상으로 봅니다.",
    "수형(水)": "얼굴이 둥근 편입니다. 사교성이 좋고 유연하게 적응하는 상으로 봅니다.",
    "혼합형": "어느 한 형에 치우치지 않은 얼굴형입니다. 여러 기질을 고루 갖춘 상으로 봅니다.",
}

# 재물운 종합: 『내 관상은 내가 본다』 '관상으로 본 재물 금전운' 설명 참고
# (코가 얼굴에 비해 크고 콧볼이 도톰, 눈썹이 수려, 턱이 넓은 조건)
WEALTH_CONDS = [
    ("nose_size", 0.26, "코가 얼굴에 비해 큰 편"),
    ("nose_width", 1.05, "콧볼이 넉넉함"),
    ("brow_len", 1.30, "눈썹이 눈보다 넉넉히 김"),
    ("jaw_ratio", 0.82, "턱이 넓은 편"),
]

WEALTH_NAMES = {"nose_size": "코 크기", "nose_width": "콧볼 폭", "brow_len": "눈썹 길이", "jaw_ratio": "턱 폭"}

SECTIONS = [
    ("【오관】 눈썹·눈·코·입 (귀는 측정 불가)",
     ["brow_len", "eye_gap", "eye_tilt", "eye_open", "nose_len", "nose_width", "nose_size",
      "mouth_width", "lip_ratio", "mouth_corner"]),
    ("【궁·부위】 명궁·전택궁·인중·턱(북악)",
     ["indang", "brow_gap", "philtrum", "jaw_ratio", "chin_len"]),
]
UNMEASURABLE = "측정 불가: 귀, 기색(얼굴빛), 점·주름, 눈빛, 옆얼굴(코와 입술의 관계)"
SIMSANG = "관상불여심상 — 관상보다 마음가짐(심상)이 더 중요하다는 말이 있습니다."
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


def mid(p, q, t=0.5):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def norm_angle(a):
    while a > 90:
        a -= 180
    while a < -90:
        a += 180
    return a


# ---------------- 측정 ----------------
def head_pose(matrix):
    try:
        R = np.asarray(matrix)[:3, :3]
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        return norm_angle(yaw), norm_angle(pitch)
    except Exception:
        return None


def rotate(points, angle_deg, center):
    a = math.radians(-angle_deg)
    c, s = math.cos(a), math.sin(a)
    cx, cy = center
    return {k: (cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c)
            for k, (x, y) in points.items()}


def compute_metrics(p):
    """p: roll 보정된 픽셀 좌표. 관상용 비율 계산."""
    ipd = dist(p["iris_a"], p["iris_b"])
    face_w = dist(p["cheek_a"], p["cheek_b"])
    face_h = dist(p["top"], p["chin"])

    eye_len = (dist(p["eye_a_out"], p["eye_a_in"]) + dist(p["eye_b_out"], p["eye_b_in"])) / 2
    eye_h = (dist(p["eye_a_up"], p["eye_a_low"]) + dist(p["eye_b_up"], p["eye_b_low"])) / 2
    inner_gap = dist(p["eye_a_in"], p["eye_b_in"])

    # 눈꼬리 각도: 바깥 끝이 안쪽 끝보다 위면 +
    tilts = []
    for o, i in [("eye_a_out", "eye_a_in"), ("eye_b_out", "eye_b_in")]:
        tilts.append(math.degrees(math.atan2(p[i][1] - p[o][1], abs(p[o][0] - p[i][0]))))

    brow_len = (dist(p["brow_a_out"], p["brow_a_in"]) + dist(p["brow_b_out"], p["brow_b_in"])) / 2
    mouth_w = dist(p["mouth_a"], p["mouth_b"])

    # 입꼬리: 입 중앙(안쪽 입술 사이)보다 입꼬리가 위면 +
    lip_c = mid(p["lip_in_up"], p["lip_in_low"])
    corners = []
    for k in ("mouth_a", "mouth_b"):
        corners.append(math.degrees(math.atan2(lip_c[1] - p[k][1], abs(p[k][0] - lip_c[0]) or 1e-6)))

    # 좌우 대칭: 중심선 기준 좌우 거리 차이 + 높이 차이
    mx = statistics.mean(p[k][0] for k in MIDLINE)
    diffs = [abs((mx - p[a][0]) - (p[b][0] - mx)) + abs(p[a][1] - p[b][1]) for a, b in SYM_PAIRS]

    lower = dist(p["subnasale"], p["chin"])
    return {
        "face_ratio": face_h / face_w,
        "jaw_ratio": dist(p["jaw_a"], p["jaw_b"]) / face_w,
        "forehead_ratio": dist(p["fh_a"], p["fh_b"]) / face_w,
        "mid_lower": dist(p["glabella"], p["subnasale"]) / lower,
        "brow_len": brow_len / eye_len,
        "eye_gap": inner_gap / eye_len,
        "eye_tilt": sum(tilts) / 2,
        "eye_open": eye_h / eye_len,
        "nose_len": dist(p["nasion"], p["subnasale"]) / face_h,
        "nose_width": dist(p["ala_a"], p["ala_b"]) / inner_gap,
        "nose_size": dist(p["ala_a"], p["ala_b"]) / face_w,
        "mouth_width": mouth_w / ipd,
        "lip_ratio": dist(p["lip_top"], p["lip_bottom"]) / mouth_w,
        "mouth_corner": sum(corners) / 2,
        "indang": dist(p["brow_a_in"], p["brow_b_in"]) / eye_len,
        "brow_gap": (dist(p["brow_a_mid"], p["eye_a_up"]) + dist(p["brow_b_mid"], p["eye_b_up"])) / 2 / ipd,
        "philtrum": dist(p["subnasale"], p["lip_top"]) / lower,
        "chin_len": lower / face_h,      # 입 모양 영향을 줄이려고 코밑 기준
        "asym": statistics.mean(diffs) / face_w,
    }


def evaluate(frame, res):
    """측정 조건 점검. 반환: (checks, 원본 좌표, metrics)"""
    H, W = frame.shape[:2]
    if not res.face_landmarks:
        return [("얼굴", False, "-", "얼굴이 보이지 않습니다. 가이드 안에 얼굴을 넣어주세요.")], None, None

    lms = res.face_landmarks[0]
    pts = {k: (lms[i].x * W, lms[i].y * H) for k, i in LM.items()}
    checks = []

    cx = (pts["cheek_a"][0] + pts["cheek_b"][0]) / 2
    cy = (pts["top"][1] + pts["chin"][1]) / 2
    dx, dy = (cx - W / 2) / W, (cy - H / 2) / H
    tol = CHECK["center_tol"]
    msg = ("오른쪽으로 조금 이동하세요." if dx < -tol else "왼쪽으로 조금 이동하세요." if dx > tol
           else "얼굴을 조금 아래로 내리세요." if dy < -tol else "얼굴을 조금 위로 올리세요." if dy > tol else "")
    checks.append(("위치", not msg, f"x{dx:+.2f} y{dy:+.2f}", msg))

    size = dist(pts["cheek_a"], pts["cheek_b"]) / W
    msg = ("조금 가까이 오세요." if size < CHECK["size_min"]
           else "조금 뒤로 가세요." if size > CHECK["size_max"] else "")
    checks.append(("거리", not msg, f"{size:.2f}", msg))

    a, b = sorted([pts["iris_a"], pts["iris_b"]])
    roll = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    ok = abs(roll) <= CHECK["roll_max"]
    checks.append(("기울기", ok, f"{roll:+.1f}°", "" if ok else "고개를 바로 세우세요."))

    pose = head_pose(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    if pose:
        yaw, pitch = pose
        ok = abs(yaw) <= CHECK["yaw_max"]
        checks.append(("좌우 회전", ok, f"{yaw:+.1f}°", "" if ok else "정면을 똑바로 보세요."))
        ok = abs(pitch) <= CHECK["pitch_max"]
        checks.append(("상하 각도", ok, f"{pitch:+.1f}°", "" if ok else "턱 높이를 조절해 카메라를 정면으로 보세요."))
    else:
        checks.append(("좌우/상하", True, "측정 불가", ""))

    bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    smile = max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0))
    jaw_open = bs.get("jawOpen", 0)
    blink = max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0))
    press = max(bs.get("mouthPressLeft", 0), bs.get("mouthPressRight", 0),
                bs.get("mouthRollLower", 0), bs.get("mouthRollUpper", 0))
    ok = smile <= CHECK["smile_max"] and jaw_open <= CHECK["jaw_open_max"]
    checks.append(("표정", ok, f"웃음{smile:.2f} 입{jaw_open:.2f}", "" if ok else "무표정으로 입을 다물어 주세요."))
    ok = press <= CHECK["press_max"]
    checks.append(("입술 힘", ok, f"{press:.2f}", "" if ok else "입술에 힘을 빼고 가볍게 다물어 주세요."))
    ok = blink <= CHECK["blink_max"]
    checks.append(("눈", ok, f"{blink:.2f}", "" if ok else "눈을 편하게 떠 주세요."))

    xs = [x for x, _ in pts.values()]
    ys = [y for _, y in pts.values()]
    x0, x1 = max(int(min(xs)), 0), min(int(max(xs)), W)
    y0, y1 = max(int(min(ys)), 0), min(int(max(ys)), H)
    roi = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    if roi.size > 0:
        half = roi.shape[1] // 2
        bright = float(roi.mean())
        diff = abs(float(roi[:, :half].mean()) - float(roi[:, half:].mean())) if half > 0 else 0.0
        msg = ("얼굴이 어둡습니다. 조명을 밝게 해 주세요." if bright < CHECK["bright_min"]
               else "얼굴이 너무 밝습니다. 강한 빛을 피해 주세요." if bright > CHECK["bright_max"]
               else "빛이 한쪽에서만 비칩니다. 정면 조명이 좋습니다." if diff > CHECK["bright_diff_max"] else "")
        checks.append(("조명", not msg, f"{bright:.0f} 차이{diff:.0f}", msg))

    return checks, pts, compute_metrics(rotate(pts, roll, (cx, cy)))


# ---------------- 풀이 ----------------
def interpret(key, value):
    """(제목, 이름, 풀이, 경계여부)"""
    title, bins = RULES[key]
    chosen = bins[-1]
    for b in bins:
        if value < b[0]:
            chosen = b
            break
    border = False
    for upper, _, _ in bins[:-1]:
        margin = BORDER_ABS if key in ANGLE_KEYS else abs(upper) * BORDER_REL
        if abs(value - upper) <= margin:
            border = True
    return title, chosen[1], chosen[2], border


OHYEONG_ORDER = ["목형(木)", "화형(火)", "토형(土)", "금형(金)", "수형(水)"]


def ohyeong_distance(m):
    """각 형의 기준까지 남은 거리 (0이면 해당 형). 혼합형일 때 경향 판단용."""
    fr, jr, fh = m["face_ratio"], m["jaw_ratio"], m["forehead_ratio"]
    pos = lambda x: max(0.0, x)
    return {
        "목형(木)": pos(1.30 - fr) / 0.15,
        "화형(火)": pos(0.12 - (fh - jr)) / 0.12,
        "토형(土)": pos(0.85 - jr) / 0.10 + pos(fr - 1.10) / 0.15,
        "금형(金)": pos(0.85 - jr) / 0.10,
        "수형(水)": pos(fr - 1.15) / 0.15,
    }


def classify_ohyeong(m):
    """오형 분류 (문헌마다 사각형을 토형/금형으로 다르게 보므로 여기서는
    '넓고 두툼한 사각=토형', '각진 네모=금형'으로 구분).
    반환: (형 이름, 경향 형 또는 None)"""
    fr, jr, fh = m["face_ratio"], m["jaw_ratio"], m["forehead_ratio"]
    if fr >= 1.30:
        return "목형(木)", None
    if fh - jr >= 0.12:
        return "화형(火)", None
    if jr >= 0.85 and fr < 1.10:
        return "토형(土)", None
    if jr >= 0.85:
        return "금형(金)", None
    if fr < 1.15:
        return "수형(水)", None
    d = ohyeong_distance(m)
    return "혼합형", min(OHYEONG_ORDER, key=lambda k: d[k])


def ohyeong_border(m):
    """판정 기준선 근처면 가까운 다른 형 이름, 아니면 None"""
    fr, jr, fh = m["face_ratio"], m["jaw_ratio"], m["forehead_ratio"]
    oh, _ = classify_ohyeong(m)
    near = []
    if abs(fr - 1.30) <= 0.02:
        near.append("목형(木)" if oh != "목형(木)" else "혼합형")
    if abs((fh - jr) - 0.12) <= 0.01:
        near.append("화형(火)")
    if abs(jr - 0.85) <= 0.02:
        near.append("금형(金)" if fr >= 1.10 else "토형(土)")
    if abs(fr - 1.15) <= 0.02:
        near.append("수형(水)")
    near = [n for n in near if n != oh]
    return near[0] if near else None


def ohyeong_label(m):
    oh, lean = classify_ohyeong(m)
    return f"혼합형({lean[:2]} 경향)" if lean else oh


def samjeong_text(upper, middle, lower):
    parts = {"상정(이마)": upper, "중정(미간~코밑)": middle, "하정(코밑~턱)": lower}
    vals = [v for v in parts.values() if v]
    total = sum(vals)
    ratio = " : ".join(f"{v / total * len(vals):.2f}" for v in vals)
    if max(vals) / min(vals) < 1.15:
        return ratio, "삼정이 고르게 나뉜 편입니다. 초년·중년·말년 운이 고르게 이어지는 좋은 관상 조건으로 봅니다."
    big = max(parts, key=lambda k: parts[k] or 0)
    meaning = {"상정(이마)": "초년운과 지혜", "중정(미간~코밑)": "중년운과 실행력", "하정(코밑~턱)": "말년운과 의지"}[big]
    return ratio, f"{big}이 가장 긴 편입니다. {meaning}이 두드러진 상으로 봅니다."


def summarize(samples):
    out, cvs = {}, []
    for k in samples[0].keys():
        vals = [s[k] for s in samples if s.get(k) is not None]
        if not vals:
            continue
        med = statistics.median(vals)
        out[k] = med
        sd = statistics.pstdev(vals)
        if k not in ("eye_tilt", "mouth_corner", "asym", "upper") and med:
            cvs.append(sd / abs(med))
    mean_cv = sum(cvs) / len(cvs) if cvs else 1.0
    stability = "높음" if mean_cv < 0.02 else "보통" if mean_cv < 0.05 else "낮음"
    return out, stability, mean_cv


def agree_text(key, runs):
    """여러 회 합산일 때: 회차별 판정이 몇 번 같은지."""
    if not runs:
        return ""
    labs = [interpret(key, r[key])[1] for r in runs if r.get(key) is not None]
    if len(labs) < 2:
        return ""
    lab, n = Counter(labs).most_common(1)[0]
    return f"  [{len(labs)}회 중 {n}회 일치]"


def result_lines(m, stability, mean_cv, upper=None, hairline_used=False, runs=None, header=None):
    """결과를 (문자열, 스타일) 목록으로. 스타일: h(섹션), b(항목), t(풀이), n(안내)
    runs: 여러 회 합산일 때 회차별 측정값 목록"""
    head = header or f"측정 안정도: {stability} (평균 변동 {mean_cv * 100:.1f}%)"
    L = [(head, "n"), ("(경계) 표시는 기준선 근처라 측정마다 결과가 바뀔 수 있는 항목입니다.", "n"), ("", "n")]

    # 종합
    L.append(("【종합】 오형·삼정·오악·재물운", "h"))
    oh, lean = classify_ohyeong(m)
    agree = ""
    if runs and len(runs) > 1:
        labs = [ohyeong_label(r) for r in runs]
        lab, n = Counter(labs).most_common(1)[0]
        agree = f"  [{len(labs)}회 중 {n}회 일치]"
    nb = ohyeong_border(m)
    if lean and nb == lean:
        oh_text = f"혼합형({lean[:2]} 경향, 경계)"
    elif nb:
        oh_text = f"{ohyeong_label(m)} (경계: {'혼합형' if nb == '혼합형' else nb[:2]}과 가까움)"
    else:
        oh_text = ohyeong_label(m)
    L.append((f"■ 오형 얼굴형: {oh_text}  (세로/가로 {m['face_ratio']:.2f}, 이마폭 {m['forehead_ratio']:.2f}, 턱폭 {m['jaw_ratio']:.2f}){agree}", "b"))
    if lean:
        L.append((f"   {OHYEONG_TEXT['혼합형']} 그중 {lean[:2]}에 가장 가깝습니다: {OHYEONG_TEXT[lean]}", "t"))
    else:
        L.append((f"   {OHYEONG_TEXT[oh]}", "t"))

    middle = m["mid_lower"]
    if upper is not None and hairline_used:
        ratio, text = samjeong_text(upper, middle, 1.0)
        L.append((f"■ 삼정 비율 (상:중:하) = {ratio}", "b"))
    else:
        ratio, text = samjeong_text(None, middle, 1.0)
        L.append((f"■ 삼정 비율 (중:하) = {ratio}  ※ 머리카락선을 클릭하면 상정까지 계산", "b"))
    L.append((f"   {text}", "t"))

    t, lab, txt, border = interpret("asym", m["asym"])
    L.append((f"■ 오악 균형 · {t}: {m['asym']:.3f} → {lab}{' (경계)' if border else ''}{agree_text('asym', runs)}", "b"))
    L.append((f"   {txt}", "t"))

    met = [desc for key, th, desc in WEALTH_CONDS if m.get(key) is not None and m[key] >= th]
    near = [f"{WEALTH_NAMES[key]} {m[key]:.2f} / 기준 {th:.2f}, {'충족' if m[key] >= th else '미충족'}"
            for key, th, desc in WEALTH_CONDS
            if m.get(key) is not None and abs(m[key] - th) <= abs(th) * BORDER_REL]
    score = len(met)
    wealth = ("재물이 꾸준히 쌓이는 노력형으로 봅니다." if score <= 1
              else "중간 이상의 재물운으로 봅니다." if score == 2
              else "재물운이 좋은 상으로 봅니다.")
    L.append((f"■ 재물운 종합: {score}/{len(WEALTH_CONDS)}  ({', '.join(met) if met else '해당 조건 없음'})", "b"))
    if near:
        L.append((f"   기준 근처: {'; '.join(near)} (측정에 따라 점수가 바뀔 수 있음)", "t"))
    L.append((f"   {wealth} (참고: 『내 관상은 내가 본다』 재물 금전운. 이마·광대·눈빛 조건은 측정 불가)", "t"))
    L.append(("", "n"))

    for title, keys in SECTIONS:
        L.append((title, "h"))
        for k in keys:
            if m.get(k) is None:
                L.append((f"■ {RULES[k][0]}: 데이터 없음 (이전 버전 결과에는 없는 항목)", "b"))
                continue
            t, lab, txt, border = interpret(k, m[k])
            mark = " ·미보정" if k in UNCALIBRATED else ""
            L.append((f"■ {t}: {m[k]:.2f} → {lab}{' (경계)' if border else ''}{mark}{agree_text(k, runs)}", "b"))
            L.append((f"   {txt}", "t"))
        L.append(("", "n"))

    L += [("·미보정: 계측 자료로 기준을 확인하지 못한 항목 (기준이 한쪽으로 치우쳐 있을 수 있음)", "n"),
          (UNMEASURABLE, "n"), (SIMSANG, "n"), (DISCLAIMER, "n")]
    return L


def save_result(lines, metrics=None, upper=None):
    """텍스트 결과 + (있으면) 측정값 JSON 저장. 사진은 저장하지 않음."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    stem = os.path.join(RESULT_DIR, f"face_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    with open(stem + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(s for s, _ in lines) + "\n")
    if metrics is not None:
        data = dict(metrics)
        data["upper"] = upper
        data["_version"] = 4
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    return stem + ".txt"


# ---------------- 여러 회 합산 ----------------
def parse_legacy_txt(path):
    """v2/v3 결과 txt에서 측정값 복원 (소수 둘째 자리까지 저장된 값)."""
    text = open(path, encoding="utf-8").read()
    m = {}
    title_to_key = {v[0]: k for k, v in RULES.items()}
    for mt in re.finditer(r"■ (.+?): (-?[\d.]+) → ", text):
        title = mt.group(1).replace("오악 균형 · ", "")
        key = title_to_key.get(title)
        if key and key not in LEGACY_EXCLUDE:
            m[key] = float(mt.group(2))
    mt = re.search(r"세로/가로 ([\d.]+), 이마폭 ([\d.]+), 턱폭 ([\d.]+)", text)
    if mt:
        m["face_ratio"], m["forehead_ratio"] = float(mt.group(1)), float(mt.group(2))
        m["jaw_ratio"] = float(mt.group(3))
    mt = re.search(r"\(상:중:하\) = ([\d.]+) : ([\d.]+) : ([\d.]+)", text)
    if mt:
        u, md, lo = (float(x) for x in mt.groups())
        m["mid_lower"], m["upper"] = md / lo, u / lo
    else:
        mt = re.search(r"\(중:하\) = ([\d.]+) : ([\d.]+)", text)
        if mt:
            m["mid_lower"] = float(mt.group(1)) / float(mt.group(2))
    return m


def load_runs(paths):
    runs, used = [], []
    jsons = {os.path.splitext(p)[0] for p in paths if p.endswith(".json")}
    for p in sorted(paths):
        stem, ext = os.path.splitext(p)
        if ext == ".txt" and stem in jsons:
            continue                      # 같은 회차의 JSON이 있으면 JSON 사용
        try:
            if ext == ".json":
                data = json.load(open(p, encoding="utf-8"))
                data.pop("_version", None)
            elif ext == ".txt":
                data = parse_legacy_txt(p)
            else:
                continue
        except Exception as e:
            print(f"건너뜀: {os.path.basename(p)} ({e})")
            continue
        if {"face_ratio", "jaw_ratio", "forehead_ratio", "mid_lower"} <= set(data):
            runs.append(data)
            used.append(os.path.basename(p))
        else:
            print(f"건너뜀: {os.path.basename(p)} (필요한 값이 없음)")
    return runs, used


def combine(paths):
    if not paths:
        paths = [p for p in glob.glob(os.path.join(RESULT_DIR, "face_*.*"))
                 if p.endswith((".json", ".txt"))]
    runs, used = load_runs(paths)
    if len(runs) < 2:
        raise SystemExit(f"합산할 결과가 2개 이상 필요합니다. (읽은 결과 {len(runs)}개, 폴더: {RESULT_DIR})")
    keys = set().union(*runs)
    merged, cvs = {}, []
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None]
        if not vals:
            continue
        merged[k] = statistics.median(vals)
        if k not in ("eye_tilt", "mouth_corner", "asym", "upper") and merged[k] and len(vals) > 1:
            cvs.append(statistics.pstdev(vals) / abs(merged[k]))
    mean_cv = sum(cvs) / len(cvs) if cvs else 0.0
    stab = "높음" if mean_cv < 0.02 else "보통" if mean_cv < 0.05 else "낮음"
    upper = merged.pop("upper", None)
    header = f"여러 회 합산: {len(runs)}회 중앙값 · 회차 간 변동 {mean_cv * 100:.1f}% ({stab})"
    lines = result_lines(merged, stab, mean_cv, upper=upper, hairline_used=upper is not None,
                         runs=runs, header=header)
    lines.append((f"합산한 파일: {', '.join(used)}", "n"))
    text = "\n".join(s for s, _ in lines)
    print(text)
    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, f"combined_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n저장: {out}")


# ---------------- 12궁 위치 (대략) ----------------
def palace_points(p):
    """관상 12궁의 대략 위치 (통설 기준 근사). 원본 좌표 p 사용."""
    def outward(o, i, t=0.6):
        return (o[0] + (o[0] - i[0]) * t, o[1] + (o[1] - i[1]) * t)
    fore_mid = mid(p["top"], p["glabella"])
    return [
        ("명궁", p["glabella"]),
        ("질액궁", p["bridge"]),
        ("재백궁", p["nose_tip"]),
        ("관록궁", fore_mid),
        ("형제궁", p["brow_a_mid"]), ("형제궁", p["brow_b_mid"]),
        ("전택궁", mid(p["brow_a_mid"], p["eye_a_up"])), ("전택궁", mid(p["brow_b_mid"], p["eye_b_up"])),
        ("처첩궁", outward(p["eye_a_out"], p["eye_a_in"])), ("처첩궁", outward(p["eye_b_out"], p["eye_b_in"])),
        ("남녀궁", mid(p["eye_a_low"], p["ala_a"], 0.3)), ("남녀궁", mid(p["eye_b_low"], p["ala_b"], 0.3)),
        ("노복궁", mid(p["chin"], p["jaw_a"], 0.5)), ("노복궁", mid(p["chin"], p["jaw_b"], 0.5)),
        ("천이궁", p["fh_a"]), ("천이궁", p["fh_b"]),
        ("복덕궁", mid(p["brow_a_out"], p["fh_a"], 0.5)), ("복덕궁", mid(p["brow_b_out"], p["fh_b"], 0.5)),
        ("부모궁", mid(p["top"], p["fh_a"], 0.4)), ("부모궁", mid(p["top"], p["fh_b"], 0.4)),
    ]


# ---------------- 화면 ----------------
PAIR_RIGHT = {"전택궁", "남녀궁", "복덕궁", "노복궁"}   # 오른쪽에 이름을 표시할 쌍


def wrap(draw, text, font, width):
    indent = "   " if text.startswith("   ") else ""
    out, line = [], ""
    for ch in text:
        if draw.textlength(line + ch, font=font) > width and line.strip():
            out.append(line)
            line = indent + ch
        else:
            line += ch
    out.append(line)
    return out


def paginate(draw, lines, fonts, width, height):
    """(문자열, 스타일) → 페이지 목록. 각 페이지는 (문자열, 스타일, 줄높이) 목록."""
    big, midf, small = fonts[:3]
    pages, page, used = [], [], 0
    for text, style in lines:
        font = midf if style == "h" else small
        lh = 26 if style == "h" else 19
        for seg in (wrap(draw, text, font, width) if text else [""]):
            h = lh if seg else 8
            if used + h > height and page:
                pages.append(page)
                page, used = [], 0
            page.append((seg, style, h))
            used += h
    if page:
        pages.append(page)
    return pages


def render(frame, state, checks, pts, progress, lines, notice, fonts, page_idx, show_palace):
    H, W = frame.shape[:2]
    canvas_h = max(H, MIN_H)
    canvas = np.full((canvas_h, W + PANEL_W, 3), 30, np.uint8)
    view = frame.copy()

    all_ok = bool(checks) and all(c[1] for c in checks)
    if state != "RESULT":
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
    big, midf, small = fonts[:3]
    x0, y = W + 15, 12
    tw = PANEL_W - 30

    if state == "RESULT":
        # 12궁 표시 (정지 화면 위)
        if show_palace and pts:
            label_font = fonts[3] if len(fonts) > 3 else small
            face_cx = (pts["cheek_a"][0] + pts["cheek_b"][0]) / 2
            seen = {}
            for name, (px, py) in palace_points(pts):
                d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 220, 0))
                seen[name] = seen.get(name, 0) + 1
                # 좌우 쌍은 한쪽에만 이름 표시 (겹침 방지): 형제·처첩·천이·부모는 왼쪽, 나머지는 오른쪽
                if seen[name] == 1 and name in PAIR_RIGHT:
                    continue
                if seen[name] == 2 and name not in PAIR_RIGHT:
                    continue
                tw_ = d.textlength(name, font=label_font)
                tx = px - tw_ - 6 if px < face_cx - 5 else px + 6
                if abs(px - face_cx) <= 5:
                    tx = px + 6
                d.text((tx, py - 8), name, font=label_font, fill=(255, 255, 255),
                       stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((10, H + 8), "노란 점: 12궁 대략 위치 (g로 켜기/끄기)", font=small, fill=(200, 200, 200))
        d.text((10, H + 30), "이마 위 머리카락선을 클릭하면 상정을 포함한 삼정을 계산합니다.", font=small, fill=(255, 210, 120))

        d.text((x0, y), "관상 풀이 결과 (재미용)", font=big, fill=(255, 230, 120))
        y += 36
        pages = paginate(d, lines, fonts, tw, canvas_h - y - 40)
        page_idx %= max(len(pages), 1)
        colors = {"h": (150, 210, 255), "b": (240, 240, 240), "t": (200, 200, 200), "n": (170, 170, 170)}
        for seg, style, h in pages[page_idx] if pages else []:
            d.text((x0, y), seg, font=midf if style == "h" else small, fill=colors[style])
            y += h
        d.text((x0, canvas_h - 30),
               f"페이지 {page_idx + 1}/{len(pages)}  ·  n 다음  ·  r 다시  ·  s 저장  ·  g 12궁  ·  q 종료",
               font=small, fill=(150, 200, 255))
    else:
        title = "측정 중... 그대로 유지하세요" if state == "MEASURE" else "얼굴을 가이드에 맞춰 주세요"
        d.text((x0, y), title, font=big, fill=(255, 230, 120))
        y += 40
        for name, ok, val, _ in checks:
            d.text((x0, y), ("● " if ok else "○ ") + name, font=midf, fill=(120, 230, 120) if ok else (255, 120, 120))
            d.text((x0 + 170, y), val, font=midf, fill=(200, 200, 200))
            y += 26
        y += 10
        msgs = [c[3] for c in checks if c[3]]
        if notice:
            msgs.insert(0, notice)
        for msg in msgs[:3]:
            for seg in wrap(d, "→ " + msg, midf, tw):
                d.text((x0, y), seg, font=midf, fill=(255, 210, 120))
                y += 24
        tips = ["· 카메라는 눈높이에, 정면 조명이 좋습니다.",
                "· 안경·앞머리·마스크는 치워 주세요. 이마가 보이면 삼정 계산에 좋습니다.",
                "· 모든 항목이 초록색(●)이면 1초 뒤 자동 측정합니다."]
        ty = canvas_h - 28 * len(tips) - 34
        for t in tips:
            d.text((x0, ty), t, font=small, fill=(170, 170, 170))
            ty += 28
        d.text((x0, canvas_h - 28), "q 종료", font=midf, fill=(150, 200, 255))
        if msgs:
            d.text((15, H - 55), msgs[0], font=big, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ---------------- 메인 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="auto", help='"auto" 또는 카메라 번호')
    ap.add_argument("--combine", nargs="*", metavar="FILE",
                    help="저장된 결과 합산 (파일을 안 주면 face_results 폴더 전체)")
    args = ap.parse_args()
    if args.combine is not None:
        combine(args.combine)
        return
    cam = int(args.cam) if args.cam.isdigit() else args.cam

    fonts = (load_font(24), load_font(18), load_font(15), load_font(13))
    landmarker = load_landmarker()
    cap, idx = open_camera(cam)
    if cap is None:
        landmarker.close()
        raise SystemExit("사용 가능한 카메라를 찾지 못했습니다.")
    print(f"카메라 {idx} 사용")

    win = "face measure (fun)"
    cv2.namedWindow(win)
    click = {"y": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["y"] = (x, y)
    cv2.setMouseCallback(win, on_mouse)

    state, ok_since, samples = "GUIDE", None, []
    lines, notice, notice_until = [], "", 0.0
    frozen, frozen_pts, summary, stab, mean_cv = None, None, None, "", 0.0
    page_idx, show_palace = 0, True
    cur_upper = None
    last_ts = 0

    try:
        while True:
            if state == "RESULT":
                frame, pts, checks = frozen, frozen_pts, []
                if click["y"] is not None:
                    cx, cy = click["y"]
                    click["y"] = None
                    if cx < frame.shape[1] and cy < frame.shape[0] and cy < pts["glabella"][1]:
                        lower = dist(pts["subnasale"], pts["chin"])
                        cur_upper = (pts["glabella"][1] - cy) / lower
                        lines = result_lines(summary, stab, mean_cv, upper=cur_upper, hairline_used=True)
                        page_idx = 0
                        print(f"상정 계산: 머리카락선 y={cy}")
            else:
                ok, frame = cap.read()
                if not ok:
                    print("프레임을 읽지 못했습니다.")
                    break
                frame = cv2.flip(frame, 1)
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
                            summary, stab, mean_cv = summarize(samples)
                            lines = result_lines(summary, stab, mean_cv)
                            print("\n".join(s for s, _ in lines))
                            frozen, frozen_pts = frame.copy(), pts   # 메모리에만 보관, 저장하지 않음
                            state, page_idx, click["y"], cur_upper = "RESULT", 0, None, None
                if now > notice_until:
                    notice = ""

            out = render(frame, state, checks, pts, len(samples) / SAMPLES, lines, notice, fonts,
                         page_idx, show_palace)
            cv2.imshow(win, out)

            key = cv2.waitKey(1 if state != "RESULT" else 30) & 0xFF
            if key == ord("q"):
                break
            if state == "RESULT":
                if key == ord("r"):
                    state, ok_since, samples, frozen, frozen_pts = "GUIDE", None, [], None, None
                elif key == ord("n"):
                    page_idx += 1
                elif key == ord("g"):
                    show_palace = not show_palace
                elif key == ord("s"):
                    path = save_result(lines, summary, cur_upper)
                    print(f"저장: {path}")
                    notice = f"저장됨: {os.path.basename(path)}"
                    lines = lines + [(notice, "n")]
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
