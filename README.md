# Drawing_Circle

PyAutoGUI와 OCR을 이용해 원 그리기 점수를 자동으로 측정하고, 1픽셀 단위로 기준점을 탐색하는 자동 튜너입니다.

## 주요 기능

- 목표 원 자동/수동 보정
- 점수 영역 OCR 인식
- 반지름 175px 고정 그리기
- 기준점 기준 8방향 1px 탐색
- 최고점 파라미터 저장 및 재실행

## 설치

```powershell
pip install -r requirements.txt
```

Tesseract OCR이 필요합니다. 현재 코드는 기본적으로 다음 경로를 사용합니다.

```text
C:\Users\mjhan\AppData\Local\Programs\Tesseract-OCR\tesseract.exe
```

다른 경로에 설치했다면 `circle_tuner.py`의 `TESSERACT_PATH` 값을 수정하세요.

## 실행

```powershell
python circle_tuner.py
```

메뉴에서 원 위치 보정, 점수 인식 테스트, 자동 튜닝을 순서대로 실행하면 됩니다.

## 참고

`circle_tuner_config.json`, 실행 로그, 디버그 이미지는 개인 화면 좌표와 실행 결과가 포함되므로 저장소에 올리지 않습니다.
