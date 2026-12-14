"""
카메라 1대로 밝기 감지 + YOLO pose + 손가락(MediaPipe) 인식 + ntfy 알림

실행:
    python lux_pose_hand.py              # 영상 창 표시
    python lux_pose_hand.py --no-show    # 영상 창 없이 실행 (모니터 꺼둘 때)
종료:
    영상 창에서 q, 또는 cmd에서 Ctrl + C
기록:
    이 스크립트와 같은 폴더의 events.log
"""
import os
import sys
import json
import time
import ctypes
import argparse
import datetime
import threading
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# ===================== 설정 =====================
CAM = 0                        # 노트북 내장 카메라, CAM = 1 외장 카메라
LOW, HIGH = 60, 115            # 밝기 기준값 (0~255), lux_test.py로 측정한 값으로 수정
N = 15                         # 연속 프레임 수 이상일 때만 밝기 상태 확정 (깜빡임 방지)
G = 10                         # 연속 프레임 수 이상일 때만 제스처/손가락 변화 기록

NTFY_SERVER = "https://ntfy.sh"
NTFY_TOPIC = "CHANGE-ME-to-random-topic"   # 남이 추측하기 어려운 이름으로 변경 (아래 안내 참고)

POSE_MODEL = "yolo11n-pose.pt"
HERE = os.path.dirname(os.path.abspath(__file__))
GESTURE_MODEL = os.path.join(HERE, "gesture_recognizer.task")
GESTURE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                     "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task")
LOG = os.path.join(HERE, "events.log")
# ================================================

# 손 관절 연결선 (MediaPipe 21개 랜드마크 기준)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),            # 검지
    (5, 9), (9, 10), (10, 11), (11, 12),       # 중지
    (9, 13), (13, 14), (14, 15), (15, 16),     # 약지
    (13, 17), (17, 18), (18, 19), (19, 20),    # 새끼
    (0, 17),
]


# ---------------- 공통 ----------------
def now_str():
    return f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"


def log(msg):
    line = f"{now_str()} {msg}"
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def notify(title, message, tags=None):
    """ntfy 휴대폰 알림. 백그라운드로 보내서 카메라 처리가 멈추지 않게 함."""
    def _send():
        try:
            body = json.dumps({"topic": NTFY_TOPIC, "title": title,
                               "message": message, "tags": tags or []}).encode("utf-8")
            req = urllib.request.Request(NTFY_SERVER, data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
            log(f"NOTIFY OK  {title}")
        except Exception as e:
            log(f"NOTIFY FAIL {title} ({e})")
    threading.Thread(target=_send, daemon=True).start()


def keep_awake(on=True):
    """Windows 절전 모드 진입 방지 (모니터 꺼짐은 허용)."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def fmt_duration(sec):
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


# ---------------- 손가락 ----------------
def load_gesture_recognizer():
    if not os.path.exists(GESTURE_MODEL):
        log(f"제스처 모델 다운로드: {GESTURE_MODEL_URL}")
        urllib.request.urlretrieve(GESTURE_MODEL_URL, GESTURE_MODEL)
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=GESTURE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.GestureRecognizer.create_from_options(options)


def count_fingers(lm, w, h):
    """펼친 손가락 개수 (휴리스틱). lm: 21개 NormalizedLandmark."""
    p = [(l.x * w, l.y * h) for l in lm]

    def d(a, b):
        return ((p[a][0] - p[b][0]) ** 2 + (p[a][1] - p[b][1]) ** 2) ** 0.5

    n = 0
    # 검지~새끼: 손끝이 PIP 관절보다 손목에서 멀면 펼친 것
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if d(tip, 0) > d(pip, 0):
            n += 1
    # 엄지: 손끝이 새끼 MCP(17)에서 엄지 MCP(2)보다 멀면 펼친 것
    if d(4, 17) > d(2, 17) * 1.1:
        n += 1
    return n


def draw_hand(img, lm):
    h, w = img.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 2)
    for x, y in pts:
        cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
    return pts


# ---------------- 메인 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-show", action="store_true", help="영상 창 없이 실행")
    args = ap.parse_args()
    show = not args.no_show

    if NTFY_TOPIC.startswith("CHANGE-ME"):
        log("경고: NTFY_TOPIC이 기본값입니다. 알림을 받으려면 스크립트에서 바꿔주세요.")

    pose = YOLO(POSE_MODEL)
    recognizer = load_gesture_recognizer()

    cap = cv2.VideoCapture(CAM)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 다른 프로그램이 카메라를 쓰고 있는지 확인하세요.")

    keep_awake(True)
    log("START")

    state, cand, cnt = None, None, 0     # 밝기 상태
    dark_since = None                    # 불 꺼진 시각 (time.time())
    prev_person = None
    hand_sig, hand_cand, hand_cnt = None, None, 0
    last_ts = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log("ERROR frame read failed")
                notify("카메라 오류", f"{now_str()} 프레임을 읽지 못해 감시를 중단합니다.", ["warning"])
                break
            h, w = frame.shape[:2]

            # 1) 밝기 → 불 꺼짐/켜짐 판정
            b = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
            cur = "DARK" if b < LOW else "BRIGHT" if b > HIGH else "NORMAL"
            cnt = cnt + 1 if cur == cand else 1
            cand = cur
            if cnt >= N and cur != state:
                prev, state = state, cur
                log(f"BRIGHTNESS {state} value={b:.1f}")
                if prev is None:
                    light = "꺼짐" if state == "DARK" else "켜짐"
                    notify("감시 시작", f"{now_str()} 현재 불 {light} (밝기 {b:.0f})", ["eyes"])
                    if state == "DARK":
                        dark_since = time.time()
                elif state == "DARK":
                    dark_since = time.time()
                    log("LIGHT OFF")
                    notify("불 꺼짐", f"{now_str()} 불이 꺼졌습니다 (밝기 {b:.0f})", ["new_moon"])
                elif prev == "DARK":
                    dur = f"\n꺼져 있던 시간: {fmt_duration(time.time() - dark_since)}" if dark_since else ""
                    dark_since = None
                    log("LIGHT ON")
                    notify("불 켜짐", f"{now_str()} 불이 켜졌습니다 (밝기 {b:.0f}){dur}", ["bulb"])

            # 2) YOLO pose
            res = pose(frame, verbose=False)[0]
            n_person = 0 if res.boxes is None else len(res.boxes)
            if n_person != prev_person:
                prev_person = n_person
                log(f"PERSON count={n_person}")

            # 3) 손가락 + 제스처 (MediaPipe)
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            g = recognizer.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            out = res.plot() if show else None
            hands = []
            for i, lm in enumerate(g.hand_landmarks):
                fingers = count_fingers(lm, w, h)
                gesture = g.gestures[i][0].category_name if g.gestures and g.gestures[i] else "None"
                side = g.handedness[i][0].category_name if g.handedness and g.handedness[i] else "?"
                hands.append(f"{side}:{fingers}/{gesture}")
                if show:
                    pts = draw_hand(out, lm)
                    cv2.putText(out, f"{side} {fingers} {gesture}", (pts[0][0], pts[0][1] + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            sig = " ".join(sorted(hands)) or "no hand"
            hand_cnt = hand_cnt + 1 if sig == hand_cand else 1
            hand_cand = sig
            if hand_cnt >= G and sig != hand_sig:
                hand_sig = sig
                log(f"HAND {sig}")

            # 4) 화면 표시
            if show:
                cv2.putText(out, f"brightness {b:.1f} {state}  person {n_person}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("lux + pose + hand", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        recognizer.close()
        if show:
            cv2.destroyAllWindows()
        keep_awake(False)
        log("STOP")
        notify("감시 종료", f"{now_str()} 프로그램이 종료되었습니다.", ["stop_sign"])
        time.sleep(3)   # 종료 알림 전송 대기


if __name__ == "__main__":
    main()
