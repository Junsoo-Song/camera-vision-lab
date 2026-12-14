"""
카메라 1대로 밝기 감지 + YOLO pose를 동시에 실행
- 종료: 영상 창에서 q, 또는 cmd에서 Ctrl + C
- 이벤트 기록: 이 스크립트와 같은 폴더의 events.log
"""
import os
import datetime
import cv2
from ultralytics import YOLO

# ===== 설정 =====
CAM = 0                       # 노트북 내장 카메라
LOW, HIGH = 60, 200           # 밝기 기준값 (0~255), lux_test.py로 측정한 값으로 수정
N = 15                        # 연속 프레임 수 이상일 때만 판정 (깜빡임 방지)
SHOW = True                   # False: 영상 창 없이 실행 (화면 꺼둘 때)
MODEL = "yolo11n-pose.pt"
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.log")
# ================


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(CAM)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 다른 프로그램이 카메라를 쓰고 있는지 확인하세요.")

    state, cand, cnt = None, None, 0
    prev_person = None
    log("START")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log("ERROR frame read failed")
                break

            # 1) 밝기 (원본 프레임 기준)
            b = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
            cur = "DARK" if b < LOW else "BRIGHT" if b > HIGH else "NORMAL"
            cnt = cnt + 1 if cur == cand else 1
            cand = cur
            if cnt >= N and cur != state:
                state = cur
                log(f"BRIGHTNESS {state} value={b:.1f}")

            # 2) YOLO pose (같은 프레임 사용)
            res = model(frame, verbose=False)[0]
            n_person = 0 if res.boxes is None else len(res.boxes)
            if n_person != prev_person:
                prev_person = n_person
                log(f"PERSON count={n_person}")

            # 3) 화면 표시
            if SHOW:
                out = res.plot()
                cv2.putText(out, f"brightness {b:.1f} {state}  person {n_person}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("lux + pose", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        log("STOP")


if __name__ == "__main__":
    main()
