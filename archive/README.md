# archive

개발 과정의 이전 버전입니다. 새로 쓸 때는 저장소 최상위의 `face_measure.py`, `lux_monitor.py`를 사용하세요.

| 파일 | 내용 |
|---|---|
| `face_measure_v1.py` | 얼굴 측정 가이드 + 관상 풀이 첫 버전 (10개 항목) |
| `face_measure_v2.py` | 오형, 삼정(머리카락선 클릭), 오관, 12궁 위치 표시 추가 |
| `face_measure_v3.py` | 경계값 표시, 혼합형 경향, 여러 회 합산(`--combine`) 추가 |
| `lux_pose_test.py` | 밝기 감지 + YOLO pose 최초 통합본 (알림 없음) |
| `lux_pose_hand.py` | 밝기 + pose + 손가락 + ntfy 알림 (카메라 번호 고정, 설정이 코드 안에 있음) |

`lux_pose_hand.py`의 `NTFY_TOPIC`은 자리표시자(`CHANGE-ME-...`)로 바꿔 두었습니다.
