import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import optuna
import pyautogui
import pytesseract


# ============================================================
# 기본 설정
# ============================================================

CONFIG_PATH = "circle_tuner_config.json"
BEST_PATH = "circle_tuner_best.json"
LOG_PATH = "circle_tuner_log.csv"

# 미스터한 PC의 Tesseract 설치 경로
TESSERACT_PATH = r"C:\Users\mjhan\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
else:
    print("[경고] Tesseract 실행 파일을 찾지 못했습니다.")
    print("확인 경로:", TESSERACT_PATH)


# 마우스를 화면 왼쪽 위 모서리로 보내면 긴급 정지
pyautogui.FAILSAFE = True

# PyAutoGUI 내부 duration 오류 방지를 위해 직접 sleep으로 제어
pyautogui.PAUSE = 0.0
pyautogui.MINIMUM_DURATION = 0.01

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 유틸
# ============================================================

def pause_exit():
    print()
    input("Enter를 누르면 종료합니다...")


def get_mouse_point(message):
    print()
    print(message)
    input("마우스를 해당 위치에 올린 뒤 Enter를 누르세요...")
    p = pyautogui.position()
    print(f"저장 좌표: ({p.x}, {p.y})")
    return [int(p.x), int(p.y)]


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"{CONFIG_PATH} 파일이 없습니다.\n"
            f"먼저 좌표 보정을 실행하세요.\n"
            f"명령어: python circle_tuner.py --calibrate"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 좌표 보정
# ============================================================

def calibrate():
    print("=== 좌표 보정 시작 ===")
    print()
    print("주의사항")
    print("1. 브라우저 창 위치와 크기를 고정하세요.")
    print("2. 페이지 확대/축소 비율도 고정하세요.")
    print("3. 스크롤 위치도 고정하세요.")
    print("4. 보정 후에는 창을 움직이면 안 됩니다.")
    print()
    print("'공의 테두리를 그려보세요!' 화면을 띄운 상태에서 시작하세요.")

    center = get_mouse_point("1) 공의 정확한 중심에 마우스를 올리세요.")
    edge = get_mouse_point("2) 공 테두리의 오른쪽 끝 또는 왼쪽 끝에 마우스를 올리세요.")

    radius = int(round(distance(center, edge)))

    print()
    print("이제 손으로 아무 선이나 그려서 점수 화면을 띄우세요.")
    input("점수 화면이 뜨면 Enter를 누르세요...")

    score_tl = get_mouse_point("3) 파란 점수 글자 영역의 왼쪽 위에 마우스를 올리세요.")
    score_br = get_mouse_point("4) 파란 점수 글자 영역의 오른쪽 아래에 마우스를 올리세요.")

    retry_button = get_mouse_point("5) '다시 그리기' 버튼의 중앙에 마우스를 올리세요.")

    x1 = min(score_tl[0], score_br[0])
    y1 = min(score_tl[1], score_br[1])
    x2 = max(score_tl[0], score_br[0])
    y2 = max(score_tl[1], score_br[1])

    config = {
        "circle_center": center,
        "circle_radius": radius,
        "score_region": [x1, y1, x2 - x1, y2 - y1],
        "retry_button": retry_button,

        # 결과 화면이 뜰 때까지 대기
        "result_wait_sec": 0.9,

        # 다시 그리기 후 초기 화면 안정화 대기
        "ready_wait_sec": 0.45,
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print()
    print("=== 좌표 보정 완료 ===")
    print(f"공 중심: {center}")
    print(f"공 반지름: {radius}")
    print(f"점수 영역: {config['score_region']}")
    print(f"다시 그리기 버튼: {retry_button}")
    print(f"설정 저장: {CONFIG_PATH}")

    print()
    print("초기 화면으로 돌아가기 위해 다시 그리기 버튼을 클릭합니다.")
    pyautogui.click(retry_button[0], retry_button[1])
    time.sleep(config["ready_wait_sec"])


# ============================================================
# 점수 OCR
# ============================================================

def preprocess_score_image(img_rgb):
    """
    파란색 점수 글자만 추출해서 OCR이 읽기 쉽게 만든다.
    """
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 파란 점수 색상 추출
    lower_blue = np.array([85, 35, 35])
    upper_blue = np.array([145, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 잡음 제거
    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # OCR용: 글자는 검정, 배경은 흰색
    processed = 255 - mask

    # OCR 정확도 향상을 위해 확대
    processed = cv2.resize(
        processed,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC,
    )

    processed = cv2.GaussianBlur(processed, (3, 3), 0)

    _, processed = cv2.threshold(
        processed,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return processed


def parse_score_text(text):
    """
    OCR 결과에서 점수만 추출한다.

    예:
    5.8     -> 5.8
    58      -> 5.8
    9.2     -> 9.2
    0.92    -> 9.2 보정
    0.941   -> 9.41 보정
    95.0    -> 95.0
    950     -> 95.0
    100     -> 100.0
    """
    text = text.replace(",", ".")
    candidates = re.findall(r"\d+(?:\.\d+)?", text)

    scores = []

    for c in candidates:
        try:
            if "." in c:
                v = float(c)

                # OCR이 9.2를 0.92처럼 읽는 경우 보정
                if 0 < v < 1:
                    v = v * 10

            else:
                n = int(c)

                if n == 100:
                    v = 100.0
                elif 100 < n <= 1000:
                    # 95.0을 950으로 읽은 경우
                    v = n / 10.0
                elif 10 <= n <= 99:
                    # 5.8을 58로 읽은 경우
                    v = n / 10.0
                else:
                    v = float(n)

            if 0 <= v <= 100:
                scores.append(v)

        except ValueError:
            continue

    if not scores:
        return None

    return max(scores)


def read_score(config, debug=False):
    x, y, w, h = config["score_region"]

    screenshot = pyautogui.screenshot(region=(x, y, w, h))
    img_rgb = np.array(screenshot)

    processed = preprocess_score_image(img_rgb)

    ocr_configs = [
        "--psm 7 -c tessedit_char_whitelist=0123456789.",
        "--psm 8 -c tessedit_char_whitelist=0123456789.",
        "--psm 6 -c tessedit_char_whitelist=0123456789.",
    ]

    best_score = None
    raw_texts = []

    for ocr_config in ocr_configs:
        text = pytesseract.image_to_string(processed, config=ocr_config)
        raw_texts.append(text)

        score = parse_score_text(text)

        if score is not None:
            if best_score is None or score > best_score:
                best_score = score

    if debug:
        cv2.imwrite("debug_score_region.png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite("debug_score_processed.png", processed)

        print()
        print("OCR 원문:")
        for t in raw_texts:
            print(repr(t))
        print("인식 점수:", best_score)
        print()
        print("debug_score_region.png")
        print("debug_score_processed.png")
        print("위 두 파일을 확인하면 점수 영역이 제대로 잡혔는지 볼 수 있습니다.")

    return best_score


# ============================================================
# 원 그리기
# ============================================================

def build_circle_points(config, params):
    cx, cy = config["circle_center"]
    base_r = config["circle_radius"]

    cx += params["cx_offset"]
    cy += params["cy_offset"]

    r = base_r + params["radius_offset"]

    x_scale = params["x_scale"]
    y_scale = params["y_scale"]

    start_angle = params["start_angle"]
    close_extra = params["close_extra"]

    point_count = params["point_count"]

    points = []

    total_angle = 2 * math.pi * (1.0 + close_extra)

    for i in range(point_count):
        t = i / (point_count - 1)
        angle = start_angle + total_angle * t

        x = cx + math.cos(angle) * r * x_scale
        y = cy + math.sin(angle) * r * y_scale

        points.append((x, y))

    return points


def draw_circle(config, params):
    """
    실제 원 그리기 동작.

    동작 순서:
    1. 시작 좌표로 이동
    2. 좌클릭 누름
    3. 원 경로를 따라 이동
    4. 좌클릭 해제

    게임 제한 시간이 5초이므로 draw_duration은 최대 4.6초로 제한한다.
    """
    raw_points = build_circle_points(config, params)

    # 소수점 좌표를 실제 픽셀 좌표로 변환하고 중복 좌표 제거
    points = []
    last_point = None

    for x, y in raw_points:
        p = (int(round(x)), int(round(y)))

        if p != last_point:
            points.append(p)
            last_point = p

    if len(points) < 2:
        print("그릴 점이 너무 적습니다.")
        return

    # 5초 제한 대응: 실제 드래그 시간은 4.6초 이하로 제한
    requested_duration = float(params.get("draw_duration", 0.8))
    total_duration = max(0.15, min(requested_duration, 4.6))

    # 너무 작은 duration을 pyautogui.moveTo에 직접 넣으면 오류가 날 수 있으므로
    # moveTo는 duration=0으로 처리하고, sleep으로 직접 속도를 제어한다.
    step_sleep = total_duration / max(len(points) - 1, 1)

    # 너무 짧은 sleep은 OS 스케줄링 때문에 불안정할 수 있음
    step_sleep = max(step_sleep, 0.001)

    first_x, first_y = points[0]

    # 시작 지점으로 이동
    pyautogui.moveTo(first_x, first_y, duration=0)
    time.sleep(0.03)

    # 좌클릭 누르고 그리기 시작
    pyautogui.mouseDown(button="left")

    try:
        for x, y in points[1:]:
            pyautogui.moveTo(x, y, duration=0)
            time.sleep(step_sleep)

    finally:
        # 어떤 오류가 나도 좌클릭은 반드시 해제
        pyautogui.mouseUp(button="left")


def click_retry(config):
    x, y = config["retry_button"]
    pyautogui.click(x, y)


# ============================================================
# 저장
# ============================================================

def save_log(row):
    file_exists = os.path.exists(LOG_PATH)

    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "time",
            "trial",
            "score",
            "cx_offset",
            "cy_offset",
            "radius_offset",
            "x_scale",
            "y_scale",
            "start_angle",
            "close_extra",
            "point_count",
            "draw_duration",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_best(score, params):
    data = {
        "best_score": score,
        "params": params,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(BEST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_best():
    if not os.path.exists(BEST_PATH):
        return {
            "score": -1.0,
            "params": None,
        }

    try:
        with open(BEST_PATH, "r", encoding="utf-8") as f:
            old_best = json.load(f)

        return {
            "score": float(old_best.get("best_score", -1.0)),
            "params": old_best.get("params"),
        }

    except Exception:
        return {
            "score": -1.0,
            "params": None,
        }


# ============================================================
# Optuna 튜닝
# ============================================================

def suggest_params(trial):
    return {
        # 중심 보정
        "cx_offset": trial.suggest_int("cx_offset", -30, 30),
        "cy_offset": trial.suggest_int("cy_offset", -30, 30),

        # 반지름 보정
        "radius_offset": trial.suggest_int("radius_offset", -30, 20),

        # 실제 화면/마우스 특성상 살짝 타원이 더 높은 점수를 낼 수 있음
        "x_scale": trial.suggest_float("x_scale", 0.92, 1.08),
        "y_scale": trial.suggest_float("y_scale", 0.92, 1.08),

        # 시작 각도
        "start_angle": trial.suggest_float("start_angle", 0.0, 2 * math.pi),

        # 원 끝부분을 덜 닫거나 살짝 더 겹치게 하는 값
        "close_extra": trial.suggest_float("close_extra", -0.04, 0.10),

        # 점 개수
        "point_count": trial.suggest_int("point_count", 60, 240),

        # 게임 제한 시간은 5초. 여유를 두고 최대 4.6초.
        "draw_duration": trial.suggest_float("draw_duration", 0.25, 4.60),
    }


def run_tuning(trials):
    config = load_config()
    best = load_best()

    if best["score"] >= 0:
        print(f"기존 최고점 불러옴: {best['score']}")

    print()
    print("=== 자동 튜닝 시작 ===")
    print("중지: Ctrl + C")
    print("긴급 중지: 마우스를 화면 왼쪽 위 모서리로 이동")
    print("브라우저 창 위치, 크기, 스크롤 위치를 바꾸면 안 됩니다.")
    print("자동 튜닝은 현재 화면을 초기 화면으로 맞춘 뒤 시작합니다.")
    print()
    print("3초 후 시작합니다.")
    time.sleep(3)

    # 현재 점수 화면일 수도 있으므로 다시 그리기 좌표를 한 번 클릭
    # 초기 화면이면 빈 곳 클릭이므로 보통 영향 없음
    try:
        click_retry(config)
        time.sleep(config["ready_wait_sec"])
    except Exception:
        pass

    sampler = optuna.samplers.TPESampler(seed=None)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # 기준값 1회 먼저 시도
    study.enqueue_trial({
        "cx_offset": 0,
        "cy_offset": 0,
        "radius_offset": 0,
        "x_scale": 1.0,
        "y_scale": 1.0,
        "start_angle": 0.0,
        "close_extra": 0.02,
        "point_count": 140,
        "draw_duration": 0.9,
    })

    def objective(trial):
        params = suggest_params(trial)
        score = 0.0

        try:
            draw_circle(config, params)
            time.sleep(config["result_wait_sec"])

            detected_score = read_score(config, debug=False)

            if detected_score is None:
                print(f"[{trial.number}] 점수 인식 실패")
                score = 0.0
            else:
                score = float(detected_score)

            row = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "trial": trial.number,
                "score": score,
                **params,
            }
            save_log(row)

            if score > best["score"]:
                best["score"] = score
                best["params"] = params
                save_best(score, params)

                print()
                print(f"[{trial.number}] 최고점 갱신: {score}")
                print(params)
                print()

            else:
                print(f"[{trial.number}] score={score} / best={best['score']}")

        finally:
            # 다음 시도를 위해 다시 그리기 버튼 클릭
            click_retry(config)
            time.sleep(config["ready_wait_sec"])

        return score

    try:
        study.optimize(objective, n_trials=trials)
    except KeyboardInterrupt:
        print()
        print("사용자 중지.")
    except pyautogui.FailSafeException:
        print()
        print("긴급 정지: 마우스가 화면 왼쪽 위 모서리로 이동했습니다.")

    print()
    print("=== 튜닝 종료 ===")
    print(f"최고점: {best['score']}")
    print(f"최고 파라미터 저장 파일: {BEST_PATH}")
    print(f"전체 로그 파일: {LOG_PATH}")


# ============================================================
# 테스트 기능
# ============================================================

def test_tesseract():
    print("=== Tesseract 테스트 ===")
    print("설정 경로:", TESSERACT_PATH)

    if not os.path.exists(TESSERACT_PATH):
        print("실패: tesseract.exe를 찾지 못했습니다.")
        return

    try:
        version = pytesseract.get_tesseract_version()
        print("성공: Tesseract 버전:", version)
    except Exception as e:
        print("실패:", e)


def test_score_reading():
    config = load_config()

    print("점수 화면이 떠 있는 상태에서 실행해야 합니다.")
    print("2초 후 점수 영역을 캡처합니다.")
    time.sleep(2)

    score = read_score(config, debug=True)

    print()
    print(f"테스트 점수 인식 결과: {score}")


def replay_best():
    config = load_config()

    if not os.path.exists(BEST_PATH):
        raise FileNotFoundError(
            f"{BEST_PATH} 파일이 없습니다. 먼저 자동 튜닝을 실행하세요."
        )

    with open(BEST_PATH, "r", encoding="utf-8") as f:
        best = json.load(f)

    params = best["params"]

    print(f"저장된 최고점: {best['best_score']}")
    print("3초 후 최고 파라미터로 1회 다시 그립니다.")
    time.sleep(3)

    draw_circle(config, params)
    time.sleep(config["result_wait_sec"])

    score = read_score(config, debug=True)
    print(f"이번 점수: {score}")


def test_draw_once():
    """
    좌표 보정값 기준으로 기본 원을 1회 그리는 테스트.
    점수 OCR까지 확인한다.
    """
    config = load_config()

    params = {
        "cx_offset": 0,
        "cy_offset": 0,
        "radius_offset": 0,
        "x_scale": 1.0,
        "y_scale": 1.0,
        "start_angle": 0.0,
        "close_extra": 0.02,
        "point_count": 140,
        "draw_duration": 0.9,
    }

    print("3초 후 기본 원을 1회 그립니다.")
    print("초기 화면을 띄워두세요.")
    time.sleep(3)

    draw_circle(config, params)
    time.sleep(config["result_wait_sec"])

    score = read_score(config, debug=True)
    print(f"이번 점수: {score}")


# ============================================================
# 메뉴
# ============================================================

def interactive_menu():
    print()
    print("======================================")
    print(" 원 그리기 자동 튜닝기")
    print("======================================")
    print("1. Tesseract 테스트")
    print("2. 좌표 보정")
    print("3. 점수 인식 테스트")
    print("4. 자동 튜닝 시작")
    print("5. 저장된 최고값으로 1회 실행")
    print("6. 기본 원 1회 그리기 테스트")
    print("0. 종료")
    print()

    choice = input("번호를 선택하세요: ").strip()

    if choice == "1":
        test_tesseract()
    elif choice == "2":
        calibrate()
    elif choice == "3":
        test_score_reading()
    elif choice == "4":
        n = input("반복 횟수 입력, 기본 200: ").strip()
        trials = int(n) if n else 200
        run_tuning(trials)
    elif choice == "5":
        replay_best()
    elif choice == "6":
        test_draw_once()
    elif choice == "0":
        return
    else:
        print("잘못된 선택입니다.")


# ============================================================
# 메인
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--calibrate", action="store_true", help="좌표 보정")
    parser.add_argument("--trials", type=int, default=None, help="자동 튜닝 반복 횟수")
    parser.add_argument("--test-score", action="store_true", help="점수 OCR 테스트")
    parser.add_argument("--test-tesseract", action="store_true", help="Tesseract 설치 테스트")
    parser.add_argument("--replay-best", action="store_true", help="저장된 최고 파라미터로 1회 실행")
    parser.add_argument("--test-draw", action="store_true", help="기본 원 1회 그리기 테스트")

    args = parser.parse_args()

    # 아무 옵션 없이 실행하면 메뉴 표시
    if len(sys.argv) == 1:
        interactive_menu()
        return

    if args.test_tesseract:
        test_tesseract()
    elif args.calibrate:
        calibrate()
    elif args.test_score:
        test_score_reading()
    elif args.replay_best:
        replay_best()
    elif args.test_draw:
        test_draw_once()
    elif args.trials is not None:
        run_tuning(args.trials)
    else:
        interactive_menu()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print()
        print("=== 오류 발생 ===")
        print(type(e).__name__)
        print(e)

    pause_exit()