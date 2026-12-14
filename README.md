# camera-vision-lab

노트북 카메라 하나로 하는 두 가지 실험입니다.

| 스크립트 | 하는 일 |
|---|---|
| `lux_monitor.py` | 밝기로 **불 꺼짐/켜짐**을 감지해 휴대폰(ntfy)으로 알림, YOLO pose로 사람 수 기록, MediaPipe로 손가락 개수·제스처 인식 |
| `face_measure.py` | 얼굴 랜드마크로 비율을 측정하고 **관상 풀이(재미용)** 를 표시. 측정 가이드, 여러 회 합산 지원 |

> ⚠️ `face_measure.py`의 관상 풀이는 **재미용**입니다. 얼굴 생김새로 성격이나 운을 예측한다는 과학적 근거는 없습니다.
> 다른 사람을 측정할 때는 반드시 본인 동의를 받고, 채용·평가 같은 판단에 쓰지 마세요.

---

## 1. 설치

Python 3 (MediaPipe가 지원하는 버전)과 카메라가 필요합니다.

```bash
pip install -r requirements.txt
```

모델 파일은 첫 실행 때 자동으로 내려받습니다 (`yolo11n-pose.pt`, `gesture_recognizer.task`, `face_landmarker.task`).

## 2. lux_monitor.py — 불 꺼짐/켜짐 알림

### 설정

```bash
copy config.example.json config.json      # Windows
cp config.example.json config.json        # macOS / Linux
```

| 키 | 기본값 | 설명 |
|---|---|---|
| `cam` | `"auto"` | `"auto"` 자동 탐색, `0`/`1` 카메라 번호, `"rtsp://..."` IP 카메라 |
| `low` | `60` | 이 값보다 어두우면 DARK (불 꺼짐). 설치 환경에서 측정해 조정 |
| `high` | `115` | 이 값보다 밝으면 BRIGHT |
| `stable_frames` | `15` | 이 프레임 수 이상 유지될 때만 상태 확정 (깜빡임 방지) |
| `hand_stable_frames` | `10` | 손 상태 변화 기록 기준 프레임 수 |
| `ntfy_server` | `https://ntfy.sh` | ntfy 서버 |
| `ntfy_topic` | `""` | 휴대폰 ntfy 앱에서 구독한 주제. 비우면 알림 없이 로그만 기록 |

- `config.json`은 `.gitignore`에 들어 있어 **저장소에 올라가지 않습니다.**
- 환경변수 `NTFY_TOPIC`이 있으면 `config.json`보다 우선합니다.
- ntfy 공개 서버의 주제는 이름을 아는 사람이면 누구나 구독할 수 있으니, 추측하기 어려운 이름을 쓰세요.

### 실행

```bash
python lux_monitor.py              # 영상 창 표시 (q로 종료)
python lux_monitor.py --no-show    # 창 없이 실행 (모니터를 꺼둘 때, Ctrl + C로 종료)
```

- 감시 시작·종료, 불 꺼짐, 불 켜짐(꺼져 있던 시간 포함) 시 알림을 보냅니다.
- 기록은 같은 폴더의 `events.log`에 남습니다.
- Windows에서는 실행 중 절전 진입을 막습니다. 모니터만 꺼지는 것은 허용합니다.
- 카메라 자동 노출 때문에 밝기는 **상대값(0~255)** 입니다. 실제 조도(lux)가 아닙니다.

## 3. face_measure.py — 얼굴 비율 측정 + 관상 풀이 (재미용)

### 실행

```bash
python face_measure.py              # 카메라 자동 탐색
python face_measure.py --cam 1      # 카메라 번호 지정
python face_measure.py --combine    # face_results 폴더의 저장 결과를 중앙값으로 합산
```

### 측정 순서

1. 화면 가이드(타원)에 얼굴을 맞춥니다. 위치, 거리, 기울기, 좌우 회전(±3°), 상하 각도, 표정, 입술 힘, 눈, 조명 조건이 모두 통과하면 1초 뒤 자동으로 측정합니다.
2. 30프레임의 중앙값으로 결과를 냅니다.
3. 결과 화면 조작

| 키·조작 | 기능 |
|---|---|
| 이마 위 머리카락선 클릭 | 상정을 포함한 삼정 비율 계산 |
| `n` | 다음 페이지 |
| `g` | 12궁 대략 위치 표시 켜기·끄기 |
| `s` | 결과 저장 (`face_results/face_날짜_시각.txt` + `.json`) |
| `r` / `q` | 다시 측정 / 종료 |

### 풀이 항목

| 구분 | 항목 |
|---|---|
| 종합 | 오형(목·화·토·금·수, 혼합형 경향), 삼정, 오악 균형(좌우 대칭), 재물운 종합 |
| 오관 | 눈썹 길이, 눈 사이, 눈꼬리, 눈 크기, 코 길이·콧볼·코 크기, 입 폭·입술 두께·입꼬리 |
| 궁·부위 | 명궁(인당), 전택궁, 인중, 턱 폭, 하관 길이 |
| 측정 불가 | 귀, 기색(얼굴빛), 점·주름, 눈빛, 옆얼굴 |

- `(경계)`: 측정값이 기준선 ±3% 안이라 측정마다 판정이 바뀔 수 있는 항목
- `·미보정`: 계측 자료로 기준을 확인하지 못한 항목 (기준이 한쪽으로 치우쳐 있을 수 있음)

### 저장되는 것 / 저장되지 않는 것

- 영상과 얼굴 사진은 **저장하지 않습니다.** 결과 화면의 정지 영상은 메모리에만 있습니다.
- `s`를 누를 때만 측정 수치와 풀이 문장이 `face_results/`에 저장됩니다. 이 폴더는 `.gitignore`에 들어 있습니다.

## 4. 기준값 출처

| 항목 | 기준 | 출처 |
|---|---|---|
| 눈꼬리 각도 | 한국인 평균 약 8.4° (표준편차 약 3.5°) | [1] |
| 눈 사이 / 눈 길이 | 내안각간 거리 약 35~40mm, 검열 길이 약 25~31mm (연구마다 차이 있음) | [2] [3] [4] |
| 관상 개념 (삼정·오악·오관·12궁·오형) | 통설 | [5] 등 공개 자료 |
| 재물운 종합 조건 | 코·콧볼·눈썹·턱 조건 | [6]의 재물 금전운 설명을 참고해 요약 (원문 미수록) |

그 밖의 기준값은 추정값입니다 (`·미보정` 표시).

### 참고문헌

1. Lee JY, Choung HW, Choung PH. Diagnostic analysis of vertical orbital dystopia and canthal tilt for surgical correction. *J Korean Assoc Oral Maxillofac Surg*. 2020;46(6):379-384. doi:10.5125/jkaoms.2020.46.6.379
2. 김덕훈, 문정학. 한국인 청소년의 외안부 구조에 대한 연구. *한국안광학회지*. 1998;3(1):243-247.
3. 김덕훈. 한국인 성인 여성의 외안부 형태. *한국안광학회지*. 1999;4(1):83-88.
4. Kim DH, Waidyarathna K. Correlation between Palpebral Fissure and Exophthalmos in Korean Adult Women Population. *Journal of Korean Clinical Health Science*. 2014;2(1):17-23. doi:10.15205/kschs.2014.2.1.17
5. 한국민족문화대백과사전, '관상' 항목. 한국학중앙연구원.
6. 퀴니(역학자·관상테이너). 『내 관상은 내가 본다』. 소울소사이어티.

## 5. 사용 기술

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — pose 추정
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — Face Landmarker, Gesture Recognizer
- OpenCV, Pillow, NumPy

## 6. 라이선스

이 저장소에는 라이선스를 지정하지 않았습니다. 사용하는 라이브러리는 각자의 라이선스를 따릅니다.

## 7. 폴더 구성

```
.
├── lux_monitor.py          # 불 꺼짐/켜짐 알림 + pose + 손가락
├── face_measure.py         # 얼굴 측정 + 관상 풀이 (재미용)
├── config.example.json     # lux_monitor 설정 예시 → config.json으로 복사
├── requirements.txt
├── archive/                # 이전 버전
└── README.md
```
