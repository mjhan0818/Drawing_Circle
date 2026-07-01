import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pyautogui
import pytesseract


# ============================================================
# 기본 설정
# ============================================================

CONFIG_PATH = "circle_tuner_config.json"
BEST_PATH = "circle_tuner_best.json"
LOG_PATH = "circle_tuner_log.csv"
RL_PATH = "circle_tuner_rl.json"
EXTRA_TURNS = 0.0
DISPLAY_REFRESH_HZ = 60
TARGET_DRAW_DURATION_SEC = 4.6
MOUSE_MOVES_PER_TURN = int(round(DISPLAY_REFRESH_HZ * TARGET_DRAW_DURATION_SEC))
FIXED_POINT_COUNT = int(MOUSE_MOVES_PER_TURN * (1.0 + EXTRA_TURNS)) + 1
MIN_MOUSE_MOVES_PER_TURN = 120
MAX_MOUSE_MOVES_PER_TURN = 720
MOVE_COUNT_SEARCH_DELTAS = [-36, 24, -96, 84]
TOP_CANDIDATE_LIMIT = 10
VERIFY_SCORE_THRESHOLD = 98.0
LOW_SCORE_VERIFY_THRESHOLD = 92.0
VERIFY_REPEAT_COUNT = 1
FIXED_DRAW_RADIUS = None
LOG_FIELDNAMES = [
    "time",
    "trial",
    "mode",
    "score",
    "best_score_after_trial",
    "accepted",
    "no_improve_count",
    "cx_offset",
    "cy_offset",
    "radius_offset",
    "x_scale",
    "y_scale",
    "start_angle",
    "start_radial_offset",
    "start_tangent_offset",
    "close_extra",
    "point_count",
    "draw_duration",
]

# Tesseract 설치 경로
TESSERACT_PATH = r"C:\Users\mjhan\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
else:
    print("[경고] Tesseract 실행 파일을 찾지 못했습니다.")
    print("확인 경로:", TESSERACT_PATH)

# 마우스를 화면 왼쪽 위 모서리로 보내면 긴급 정지
pyautogui.FAILSAFE = True

# PyAutoGUI 내부 duration 오류 방지. 실제 속도는 sleep으로 직접 제어한다.
pyautogui.PAUSE = 0.0
pyautogui.MINIMUM_DURATION = 0.01

FAILSAFE_MARGIN = 8


# ============================================================
# 유틸
# ============================================================

def pause_exit():
    print()
    try:
        input("Enter를 누르면 종료합니다...")
    except EOFError:
        pass


def press_enter_to_continue():
    print()
    input("Enter를 누르면 메뉴로 돌아갑니다...")


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def radius_offset_bounds():
    if FIXED_DRAW_RADIUS is None:
        return 0, 0

    base_radius = None
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                base_radius = int(json.load(f).get("circle_radius"))
        except Exception:
            base_radius = None

    if base_radius is None:
        return -55, 45

    return FIXED_DRAW_RADIUS - base_radius, FIXED_DRAW_RADIUS - base_radius


def get_mouse_point(message):
    print()
    print(message)
    input("마우스를 해당 위치에 올린 뒤 Enter를 누르세요...")
    p = pyautogui.position()
    print(f"저장 좌표: ({p.x}, {p.y})")
    return [int(p.x), int(p.y)]


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def is_failsafe_corner(x, y, margin=FAILSAFE_MARGIN):
    screen_w, screen_h = pyautogui.size()
    near_left = x <= margin
    near_right = x >= screen_w - margin - 1
    near_top = y <= margin
    near_bottom = y >= screen_h - margin - 1
    return (near_left or near_right) and (near_top or near_bottom)


def print_failsafe_message():
    print()
    print("PyAutoGUI 안전장치로 실행을 멈췄습니다.")
    print("마우스를 화면 모서리에서 떼고 다시 실행하세요.")
    print("바로 반복되면 원/창 위치를 다시 보정하세요.")


def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"{CONFIG_PATH} 파일이 없습니다. 먼저 좌표 보정 또는 원 자동 검출 보정을 실행하세요."
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 원 자동 검출
# ============================================================

def _edge_support_score(edge_img, cx, cy, r):
    """
    원 둘레에 실제 edge가 얼마나 있는지 간단히 점수화한다.
    HoughCircle 후보가 여러 개일 때 가장 원 테두리에 가까운 후보를 고르기 위함.
    """
    h, w = edge_img.shape[:2]
    hits = 0
    total = 0

    for i in range(96):
        a = 2 * math.pi * i / 96
        x = int(round(cx + math.cos(a) * r))
        y = int(round(cy + math.sin(a) * r))

        if 1 <= x < w - 1 and 1 <= y < h - 1:
            total += 1
            patch = edge_img[y - 1:y + 2, x - 1:x + 2]
            if np.any(patch > 0):
                hits += 1

    if total == 0:
        return 0.0

    return hits / total


def circle_fits_image(cx, cy, r, w, h, margin=0):
    return (
        cx - r >= margin
        and cy - r >= margin
        and cx + r < w - margin
        and cy + r < h - margin
    )


def normalize_region(p1, p2):
    x1 = min(int(p1[0]), int(p2[0]))
    y1 = min(int(p1[1]), int(p2[1]))
    x2 = max(int(p1[0]), int(p2[0]))
    y2 = max(int(p1[1]), int(p2[1]))
    return x1, y1, x2 - x1, y2 - y1


def detect_foreground_bbox_circle(gray, min_radius, max_radius):
    for threshold in (245, 248, 250, 252):
        mask = (gray < threshold).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        ys, xs = np.where(mask > 0)
        if len(xs) < 1000:
            continue

        x1 = int(xs.min())
        x2 = int(xs.max())
        y1 = int(ys.min())
        y2 = int(ys.max())
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        if bw <= 0 or bh <= 0:
            continue

        aspect = bw / bh
        if not (0.75 <= aspect <= 1.25):
            continue

        radius = (bw + bh) / 4.0
        if not (min_radius <= radius <= max_radius):
            continue

        fill_ratio = len(xs) / max(math.pi * radius * radius, 1.0)
        if not (0.04 <= fill_ratio <= 0.95):
            continue

        return {
            "center": [int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))],
            "radius": int(round(radius)),
            "score": float(1000000 + radius),
            "method": f"foreground_bbox<{threshold}",
            "support": float(fill_ratio),
            "mask": mask,
        }

    return None


def estimate_stable_start_angle(ring_mask, cx, cy, radius):
    yy, xx = np.where(ring_mask)
    if len(xx) < 200:
        return 0.0

    distances = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    band = np.abs(distances - radius) <= 3.5
    if np.count_nonzero(band) < 100:
        band = np.abs(distances - radius) <= 7.0

    xx = xx[band]
    yy = yy[band]
    if len(xx) < 100:
        return 0.0

    angles = (np.arctan2(yy - cy, xx - cx) + 2 * math.pi) % (2 * math.pi)
    bins = np.floor(angles / (2 * math.pi) * 360).astype(int)
    bins = np.clip(bins, 0, 359)
    counts = np.bincount(bins, minlength=360).astype(np.float64)

    smoothed = np.zeros(360, dtype=np.float64)
    for shift in range(-8, 9):
        smoothed += np.roll(counts, shift)

    preferred_angles = [0, 315, 45, 270, 90, 180, 225, 135]
    best_angle = 0
    best_score = -1.0
    for angle_deg in range(360):
        continuity = smoothed[angle_deg]
        if continuity <= 0:
            continue

        nearest_preferred = min(
            abs(((angle_deg - preferred + 180) % 360) - 180)
            for preferred in preferred_angles
        )
        preference_bonus = max(0.0, 30.0 - nearest_preferred) / 30.0
        score = continuity + preference_bonus * 3.0
        if score > best_score:
            best_score = score
            best_angle = angle_deg

    return math.radians(best_angle)


def detect_ring_midline_circle(gray, min_radius, max_radius):
    """
    목표 원의 회색 테두리 두께를 직접 측정한다.
    테두리 픽셀의 중심거리 분포에서 내경/외경 반지름을 찾고,
    그 중간값을 실제 그릴 기준 반지름으로 사용한다.
    """
    candidates = []

    for bbox_threshold in (248, 250, 252):
        foreground = gray < bbox_threshold
        ys, xs = np.where(foreground)
        if len(xs) < 1000:
            continue

        x1 = int(xs.min())
        x2 = int(xs.max())
        y1 = int(ys.min())
        y2 = int(ys.max())
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        if bw <= 0 or bh <= 0:
            continue

        aspect = bw / bh
        if not (0.78 <= aspect <= 1.22):
            continue

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        approx_r = (bw + bh) / 4.0
        if not (min_radius <= approx_r <= max_radius):
            continue

        yy, xx = np.indices(gray.shape)
        distances = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        angles = (np.arctan2(yy - cy, xx - cx) + 2 * math.pi) % (2 * math.pi)

        for ring_threshold in (225, 230, 235, 240):
            ring_mask = (
                (gray < ring_threshold)
                & (gray > 120)
                & (distances >= max(0, approx_r - 30))
                & (distances <= approx_r + 30)
            )

            rs = np.round(distances[ring_mask]).astype(int)
            angle_bins = np.floor(angles[ring_mask] / (2 * math.pi) * 180).astype(int)
            if len(rs) < 300:
                continue

            coverage_by_radius = {}
            for r_value, angle_bin in zip(rs, angle_bins):
                coverage_by_radius.setdefault(int(r_value), set()).add(int(angle_bin))

            coverage_rows = [
                (r_value, len(angle_set) / 180.0)
                for r_value, angle_set in coverage_by_radius.items()
                if min_radius <= r_value <= max_radius
            ]
            if not coverage_rows:
                continue

            max_coverage = max(coverage for _, coverage in coverage_rows)
            coverage_cutoff = max(0.55, max_coverage * 0.65)
            strong_radii = [
                r_value
                for r_value, coverage in coverage_rows
                if coverage >= coverage_cutoff
            ]
            if len(strong_radii) < 2:
                continue

            inner_r = float(min(strong_radii))
            outer_r = float(max(strong_radii))
            radius = (inner_r + outer_r) / 2.0
            thickness = outer_r - inner_r

            if not (min_radius <= radius <= max_radius):
                continue
            if not (1.0 <= thickness <= 18.0):
                continue

            debug_mask = ring_mask.astype(np.uint8) * 255
            start_angle = estimate_stable_start_angle(ring_mask, cx, cy, radius)
            candidates.append({
                "center": [int(round(cx)), int(round(cy))],
                "radius": int(round(radius)),
                "score": float(3000000 + max_coverage * 10000 - abs(thickness - 5.0) * 80),
                "method": f"ring_midline<{ring_threshold}",
                "support": float(max_coverage),
                "inner_radius": inner_r,
                "outer_radius": outer_r,
                "thickness": thickness,
                "start_angle": start_angle,
                "mask": debug_mask,
            })

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["score"])


def detect_circle_auto(debug=True, search_region=None):
    """
    현재 화면에서 공의 중심과 반지름을 자동 검출한다.
    반드시 초기 화면, 즉 '공의 테두리를 그려보세요!' 화면에서 실행하는 것이 좋다.
    """
    screenshot = pyautogui.screenshot(region=search_region) if search_region else pyautogui.screenshot()
    img_rgb = np.array(screenshot)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR) if len(img_bgr.shape) == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (9, 9), 1.8)
    edge = cv2.Canny(blur, 40, 120)

    h, w = gray.shape[:2]
    min_radius = max(12, min(w, h) // 12)
    max_radius = max(min_radius + 5, min(w, h) // 2)
    offset_x = int(search_region[0]) if search_region else 0
    offset_y = int(search_region[1]) if search_region else 0

    candidates = []

    ring_candidate = detect_ring_midline_circle(gray, min_radius, max_radius)
    if ring_candidate:
        mask = ring_candidate.pop("mask")
        candidates.append(ring_candidate)
        if debug:
            cv2.imwrite("debug_auto_circle_ring_mask.png", mask)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=90,
        param2=28,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for x, y, r in circles:
            if not (min_radius <= r <= max_radius):
                continue
            if not (0 <= x < w and 0 <= y < h):
                continue
            if search_region and not circle_fits_image(x, y, r, w, h):
                continue

            support = _edge_support_score(edge, x, y, r)

            if support < 0.08:
                continue

            score = r * (1.0 + support * 4.0)
            candidates.append({
                "center": [int(x), int(y)],
                "radius": int(r),
                "score": float(score),
                "method": "hough",
                "support": float(support),
            })

    if not candidates and search_region:
        foreground_candidate = detect_foreground_bbox_circle(gray, min_radius, max_radius)
        if foreground_candidate:
            mask = foreground_candidate.pop("mask")
            candidates.append(foreground_candidate)
            if debug:
                cv2.imwrite("debug_auto_circle_mask.png", mask)

    if not candidates:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, 85])
        upper = np.array([180, 90, 255])
        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 5000:
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 0:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue

            aspect = bw / bh
            if not (0.72 <= aspect <= 1.28):
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if not (min_radius <= radius <= max_radius):
                continue
            if search_region and not circle_fits_image(cx, cy, radius, w, h):
                continue

            circularity = 4 * math.pi * area / (perimeter * perimeter)
            if circularity < 0.35:
                continue

            score = area * circularity
            candidates.append({
                "center": [int(round(cx)), int(round(cy))],
                "radius": int(round(radius)),
                "score": float(score),
                "method": "contour",
                "support": float(circularity),
            })

        if debug:
            cv2.imwrite("debug_auto_circle_mask.png", mask)

    if not candidates:
        cv2.imwrite("debug_auto_circle_screen.png", img_bgr)
        cv2.imwrite("debug_auto_circle_edge.png", edge)
        raise RuntimeError(
            "원 자동 검출 실패. 초기 화면에서 실행했는지 확인하세요. "
            "debug_auto_circle_screen.png / debug_auto_circle_edge.png 파일을 확인하세요."
        )

    best = max(candidates, key=lambda c: c["score"])
    center = [best["center"][0] + offset_x, best["center"][1] + offset_y]
    radius = best["radius"]
    start_angle = float(best.get("start_angle", 0.0))

    if debug:
        if search_region:
            full_rgb = np.array(pyautogui.screenshot())
            debug_img = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR)
            rx, ry, rw, rh = search_region
            cv2.rectangle(debug_img, (rx, ry), (rx + rw, ry + rh), (255, 0, 0), 2)
        else:
            debug_img = img_bgr.copy()

        for c in candidates:
            candidate_center = (c["center"][0] + offset_x, c["center"][1] + offset_y)
            cv2.circle(debug_img, candidate_center, c["radius"], (0, 180, 0), 1)

        cv2.circle(debug_img, tuple(center), radius, (0, 0, 255), 3)
        cv2.circle(debug_img, tuple(center), 5, (0, 255, 255), -1)

        cv2.imwrite("debug_auto_circle_detected.png", debug_img)
        cv2.imwrite("debug_auto_circle_edge.png", edge)

        print()
        print("자동 원 검출 결과")
        print(f"중심: {center}")
        print(f"반지름: {radius}")
        print(f"시작 각도: {math.degrees(start_angle):.1f}도")
        print(f"방식: {best['method']}")
        if "inner_radius" in best and "outer_radius" in best:
            print(f"내경 반지름: {best['inner_radius']:.2f}")
            print(f"외경 반지름: {best['outer_radius']:.2f}")
            print(f"테두리 두께: {best['thickness']:.2f}")
        print(f"지지율/원형도: {best['support']:.3f}")
        print("debug_auto_circle_detected.png 저장됨")

    return center, radius, start_angle


# ============================================================
# 좌표 보정
# ============================================================

def calibrate_manual():
    print("=== 수동 좌표 보정 시작 ===")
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

    _finish_calibration(center, radius, 0.0)


def calibrate_auto_circle():
    print("=== 원 자동 검출 보정 시작 ===")
    print()
    print("주의사항")
    print("1. 반드시 초기 화면을 띄우세요.")
    print("2. '공의 테두리를 그려보세요!' 화면이어야 합니다.")
    print("3. 브라우저 창 위치, 크기, 확대/축소 비율, 스크롤 위치를 고정하세요.")
    print()
    print("3초 후 현재 화면에서 공 중심과 반지름을 자동 검출합니다.")
    print()
    print("먼저 목표 원만 포함하는 검색 범위를 지정합니다.")
    search_tl = get_mouse_point("1) 원 검색 범위의 왼쪽 위에 마우스를 두고 Enter를 누르세요.")
    search_br = get_mouse_point("2) 원 검색 범위의 오른쪽 아래에 마우스를 두고 Enter를 누르세요.")
    search_region = normalize_region(search_tl, search_br)

    if search_region[2] < 40 or search_region[3] < 40:
        raise RuntimeError("원 검색 범위가 너무 작습니다. 원을 넉넉히 포함하도록 다시 지정하세요.")

    time.sleep(3)

    center, radius, start_angle = detect_circle_auto(debug=True, search_region=search_region)
    _finish_calibration(center, radius, start_angle)


def _finish_calibration(center, radius, start_angle=0.0):
    print()
    print("원 위치 설정 완료.")
    print(f"공 중심: {center}")
    print(f"공 반지름: {radius}")
    print(f"시작 각도: {math.degrees(float(start_angle)):.1f}도")
    print()
    print("이제 손으로 아무 선이나 그려서 점수 화면을 띄우세요.")
    input("점수 화면이 뜨면 Enter를 누르세요...")

    score_tl = get_mouse_point("1) 파란 점수 숫자 영역의 왼쪽 위에 마우스를 올리세요. 숫자만 넉넉히 포함하세요.")
    score_br = get_mouse_point("2) 파란 점수 숫자 영역의 오른쪽 아래에 마우스를 올리세요. 숫자만 넉넉히 포함하세요.")

    retry_button = get_mouse_point("3) '다시 그리기' 버튼의 중앙에 마우스를 올리세요.")

    x1 = min(score_tl[0], score_br[0])
    y1 = min(score_tl[1], score_br[1])
    x2 = max(score_tl[0], score_br[0])
    y2 = max(score_tl[1], score_br[1])

    if x2 - x1 < 20 or y2 - y1 < 10:
        raise RuntimeError("점수 영역이 너무 작습니다. 점수 숫자 전체를 포함하도록 다시 보정하세요.")

    config = {
        "circle_center": [int(center[0]), int(center[1])],
        "circle_radius": int(radius),
        "start_angle": float(start_angle) % (2 * math.pi),
        "score_region": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
        "retry_button": [int(retry_button[0]), int(retry_button[1])],
        "result_wait_sec": 0.9,
        "ready_wait_sec": 0.45,
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print()
    print("=== 보정 완료 ===")
    print(f"공 중심: {config['circle_center']}")
    print(f"공 반지름: {config['circle_radius']}")
    print(f"시작 각도: {math.degrees(config['start_angle']):.1f}도")
    print(f"점수 영역: {config['score_region']}")
    print(f"다시 그리기 버튼: {config['retry_button']}")
    print(f"설정 저장: {CONFIG_PATH}")

    print()
    print("초기 화면으로 돌아가기 위해 다시 그리기 버튼을 클릭합니다.")
    pyautogui.click(config["retry_button"][0], config["retry_button"][1])
    time.sleep(config["ready_wait_sec"])


# ============================================================
# 점수 OCR
# ============================================================

def preprocess_score_image(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([85, 25, 25])
    upper_blue = np.array([150, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    processed = 255 - mask
    processed = cv2.resize(processed, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
    processed = cv2.GaussianBlur(processed, (3, 3), 0)

    _, processed = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return processed


def parse_score_text(text):
    text = text.replace(",", ".")
    candidates = re.findall(r"\d+(?:\.\d+)?", text)

    scores = []

    for c in candidates:
        try:
            if "." in c:
                v = float(c)

                if 0 < v < 1:
                    v = v * 10
                elif 9.0 <= v < 10.0:
                    v = v * 10
            else:
                n = int(c)

                if n == 100:
                    v = 100.0
                elif 100 < n <= 1000:
                    v = n / 10.0
                elif 10 <= n <= 99:
                    v = float(n)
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


def fit_circle_from_points(xs, ys):
    if len(xs) < 20:
        return None

    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)

    try:
        coef, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None

    aa, bb, cc = coef
    cx = -aa / 2.0
    cy = -bb / 2.0
    radius_sq = cx * cx + cy * cy - cc
    if radius_sq <= 0:
        return None

    return cx, cy, math.sqrt(radius_sq)


def analyze_drawn_circle(config, params, debug=False):
    p = sanitize_params(params)
    target_cx = int(config["circle_center"][0] + p["cx_offset"])
    target_cy = int(config["circle_center"][1] + p["cy_offset"])
    target_r = int(config["circle_radius"] + p["radius_offset"])

    margin = max(70, int(target_r * 0.35))
    screen_w, screen_h = pyautogui.size()
    x1 = max(0, target_cx - target_r - margin)
    y1 = max(0, target_cy - target_r - margin)
    x2 = min(screen_w, target_cx + target_r + margin)
    y2 = min(screen_h, target_cy + target_r + margin)
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)

    screenshot = pyautogui.screenshot(region=(x1, y1, w, h))
    img_rgb = np.array(screenshot)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    local_cx = target_cx - x1
    local_cy = target_cy - y1
    yy, xx = np.indices(gray.shape)
    dist = np.sqrt((xx - local_cx) ** 2 + (yy - local_cy) ** 2)
    annulus = (dist >= max(0, target_r - margin)) & (dist <= target_r + margin)

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    colored_line = (sat > 45) & (val < 252)
    blue_line = (hue >= 80) & (hue <= 150) & (sat > 25) & (val < 252)
    dark_line = gray < 95
    mask = ((colored_line | blue_line | dark_line) & annulus).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(mask > 0)
    if len(xs) < 60:
        if debug:
            cv2.imwrite("debug_shape_region.png", img_bgr)
            cv2.imwrite("debug_shape_mask.png", mask)
        return {"ok": False, "text": "형태 분석 불가: 그려진 선을 찾지 못했습니다"}

    fitted = fit_circle_from_points(xs, ys)
    if fitted is None:
        return {"ok": False, "text": "형태 분석 불가: 원 피팅에 실패했습니다"}

    fit_cx, fit_cy, fit_r = fitted
    center_dx = fit_cx - local_cx
    center_dy = fit_cy - local_cy
    radius_error = fit_r - target_r

    angles = (np.arctan2(ys - local_cy, xs - local_cx) + 2 * math.pi) % (2 * math.pi)
    radial_errors = np.sqrt((xs - local_cx) ** 2 + (ys - local_cy) ** 2) - target_r
    bins = 36
    bin_ids = np.floor(angles / (2 * math.pi) * bins).astype(int)
    bin_ids = np.clip(bin_ids, 0, bins - 1)
    counts = np.bincount(bin_ids, minlength=bins)
    coverage = float(np.count_nonzero(counts) / bins)
    median_abs_error = float(np.median(np.abs(radial_errors)))
    mean_error = float(np.mean(radial_errors))

    missing_bins = np.where(counts == 0)[0]
    missing_degrees = [int(round(b * 360 / bins)) for b in missing_bins[:5]]

    parts = []
    if abs(center_dx) >= 2 or abs(center_dy) >= 2:
        parts.append(f"중심 이동 dx={center_dx:+.1f}, dy={center_dy:+.1f}")
    if abs(radius_error) >= 1.5:
        parts.append(f"반지름이 {'큼' if radius_error > 0 else '작음'}: {abs(radius_error):.1f}px")
    if abs(mean_error) >= 1.5:
        parts.append(f"선이 주로 원 {'바깥' if mean_error > 0 else '안쪽'}에 있음: {abs(mean_error):.1f}px")
    if coverage < 0.92:
        parts.append(f"선 검출 범위 {coverage * 100:.0f}%")
    if missing_degrees:
        parts.append(f"비어 있는 구간 {missing_degrees}도 근처")
    if not parts:
        parts.append("형태가 균형 잡혀 보임")

    text = (
        f"{'; '.join(parts)}; "
        f"중앙 절대 오차={median_abs_error:.1f}px; 검출 픽셀={len(xs)}"
    )

    if debug:
        debug_img = img_bgr.copy()
        cv2.circle(debug_img, (int(round(local_cx)), int(round(local_cy))), int(round(target_r)), (0, 255, 255), 1)
        cv2.circle(debug_img, (int(round(fit_cx)), int(round(fit_cy))), int(round(fit_r)), (0, 0, 255), 2)
        cv2.imwrite("debug_shape_region.png", debug_img)
        cv2.imwrite("debug_shape_mask.png", mask)

    return {
        "ok": True,
        "text": text,
        "center_dx": float(center_dx),
        "center_dy": float(center_dy),
        "radius_error": float(radius_error),
        "coverage": coverage,
        "median_abs_error": median_abs_error,
        "mean_error": mean_error,
        "pixel_count": int(len(xs)),
    }


# ============================================================
# 파라미터
# ============================================================

def default_params():
    return {
        "cx_offset": 0,
        "cy_offset": 0,
        "radius_offset": 0,
        "x_scale": 1.0,
        "y_scale": 1.0,

        # 시작 지점 관련 파라미터
        "start_angle": 0.0,
        "start_radial_offset": 0,
        "start_tangent_offset": 0,

        "close_extra": EXTRA_TURNS,
        "point_count": FIXED_POINT_COUNT,
        "draw_duration": TARGET_DRAW_DURATION_SEC,
    }


def sanitize_params(p):
    d = default_params()
    d.update(p or {})
    min_radius_offset, max_radius_offset = radius_offset_bounds()

    d["cx_offset"] = int(round(clamp(d["cx_offset"], -55, 55)))
    d["cy_offset"] = int(round(clamp(d["cy_offset"], -55, 55)))
    d["radius_offset"] = int(round(clamp(d["radius_offset"], min_radius_offset, max_radius_offset)))

    d["x_scale"] = 1.0
    d["y_scale"] = 1.0

    d["start_angle"] = float(d["start_angle"]) % (2 * math.pi)
    d["start_radial_offset"] = 0
    d["start_tangent_offset"] = 0

    d["close_extra"] = EXTRA_TURNS
    min_point_count = int(MIN_MOUSE_MOVES_PER_TURN * (1.0 + EXTRA_TURNS)) + 1
    max_point_count = int(MAX_MOUSE_MOVES_PER_TURN * (1.0 + EXTRA_TURNS)) + 1
    d["point_count"] = int(round(clamp(d["point_count"], min_point_count, max_point_count)))
    d["draw_duration"] = float(clamp(d["draw_duration"], 0.20, TARGET_DRAW_DURATION_SEC))

    return d


def mutate_params(base, strength):
    p = sanitize_params(base)
    min_radius_offset, max_radius_offset = radius_offset_bounds()

    p["cx_offset"] = int(round(clamp(p["cx_offset"] + random.gauss(0, 7 * strength), -55, 55)))
    p["cy_offset"] = int(round(clamp(p["cy_offset"] + random.gauss(0, 7 * strength), -55, 55)))
    p["radius_offset"] = int(round(clamp(
        p["radius_offset"] + random.gauss(0, 2 * strength),
        min_radius_offset,
        max_radius_offset,
    )))

    p["x_scale"] = 1.0
    p["y_scale"] = 1.0

    p["start_angle"] = (p["start_angle"] + random.gauss(0, 0.30 * strength)) % (2 * math.pi)

    # 핵심: 시작 지점 파인튜닝
    p["start_radial_offset"] = 0
    p["start_tangent_offset"] = 0

    p["close_extra"] = EXTRA_TURNS
    p["point_count"] = FIXED_POINT_COUNT
    p["draw_duration"] = clamp(p["draw_duration"] + random.gauss(0, 0.38 * strength), 0.20, 4.60)

    return sanitize_params(p)


RL_ACTIONS = [
    {"name": "rl_tiny", "strength": 0.12},
    {"name": "rl_fine", "strength": 0.24},
    {"name": "rl_mid", "strength": 0.50},
    {"name": "rl_wide", "strength": 0.90},
    {"name": "rl_escape", "strength": 1.45},
]

PARAM_ANALYSIS = {
    "cx_offset": {"scale": 55.0, "nudge": 3.0},
    "cy_offset": {"scale": 55.0, "nudge": 3.0},
    "radius_offset": {"scale": 50.0, "nudge": 3.0},
    "start_angle": {"scale": math.pi, "nudge": 0.10},
    "draw_duration": {"scale": 4.40, "nudge": 0.10},
}

LOCAL_SEARCH_STEPS = {
    "cx_offset": 1,
    "cy_offset": 1,
    "radius_offset": 1,
    "start_angle": 0.015,
    "draw_duration": 0.08,
}


def new_rl_state():
    return {
        "version": 1,
        "epsilon": 0.18,
        "actions": {
            action["name"]: {"count": 0, "value": 0.0, "best_reward": 0.0}
            for action in RL_ACTIONS
        },
        "param_effects": {
            name: {"count": 0, "direction": 0.0, "good": 0, "bad": 0}
            for name in PARAM_ANALYSIS
        },
        "last_analysis": "",
        "last_shape_analysis": "",
        "local_search": {
            "index": 0,
            "active_param": None,
            "active_direction": 0,
        },
    }


def load_rl_state():
    if not os.path.exists(RL_PATH):
        return new_rl_state()

    try:
        with open(RL_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        return new_rl_state()

    fresh = new_rl_state()
    fresh["epsilon"] = float(state.get("epsilon", fresh["epsilon"]))
    for name, stats in state.get("actions", {}).items():
        if name in fresh["actions"]:
            fresh["actions"][name]["count"] = int(stats.get("count", 0))
            fresh["actions"][name]["value"] = float(stats.get("value", 0.0))
            fresh["actions"][name]["best_reward"] = float(stats.get("best_reward", 0.0))

    for name, stats in state.get("param_effects", {}).items():
        if name in fresh["param_effects"]:
            fresh["param_effects"][name]["count"] = int(stats.get("count", 0))
            fresh["param_effects"][name]["direction"] = float(stats.get("direction", 0.0))
            fresh["param_effects"][name]["good"] = int(stats.get("good", 0))
            fresh["param_effects"][name]["bad"] = int(stats.get("bad", 0))

    fresh["last_analysis"] = str(state.get("last_analysis", ""))
    fresh["last_shape_analysis"] = str(state.get("last_shape_analysis", ""))
    if isinstance(state.get("local_search"), dict):
        fresh["local_search"].update({
            "index": int(state["local_search"].get("index", 0)),
            "active_param": state["local_search"].get("active_param"),
            "active_direction": int(state["local_search"].get("active_direction", 0)),
        })
    return fresh


def save_rl_state(state):
    with open(RL_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def choose_rl_action(state, no_improve_count):
    actions = RL_ACTIONS
    if no_improve_count >= 25:
        actions = [a for a in RL_ACTIONS if a["strength"] >= 0.50]

    epsilon = clamp(float(state.get("epsilon", 0.18)), 0.02, 0.60)
    if random.random() < epsilon:
        return random.choice(actions)

    def action_score(action):
        stats = state["actions"].get(action["name"], {})
        value = float(stats.get("value", 0.0))
        count = int(stats.get("count", 0))
        uncertainty_bonus = 0.08 / math.sqrt(count + 1)
        return value + uncertainty_bonus

    return max(actions, key=action_score)


def local_search_order():
    return [
        ("cx_offset", 1),
        ("cx_offset", -1),
        ("cy_offset", 1),
        ("cy_offset", -1),
        ("radius_offset", 1),
        ("radius_offset", -1),
        ("draw_duration", 1),
        ("draw_duration", -1),
        ("start_angle", 1),
        ("start_angle", -1),
    ]


def choose_local_search_params(best_params, state):
    search = state.setdefault("local_search", {
        "index": 0,
        "active_param": None,
        "active_direction": 0,
    })
    order = local_search_order()
    idx = int(search.get("index", 0)) % len(order)
    name, direction = order[idx]

    params = sanitize_params(best_params)
    params[name] = params[name] + LOCAL_SEARCH_STEPS[name] * direction
    params = sanitize_params(params)

    search["active_param"] = name
    search["active_direction"] = direction

    direction_text = "증가" if direction > 0 else "감소"
    return params, f"로컬탐색:{param_label(name)} {direction_text}", f"local:{name}:{direction}"


def update_local_search_state(state, accepted):
    search = state.setdefault("local_search", {
        "index": 0,
        "active_param": None,
        "active_direction": 0,
    })

    order = local_search_order()
    if accepted:
        # 같은 방향을 한 번 더 확인한다.
        return

    search["index"] = (int(search.get("index", 0)) + 1) % len(order)
    search["active_param"] = None
    search["active_direction"] = 0


def update_rl_state(state, action_name, reward):
    if not action_name:
        return

    stats = state["actions"].setdefault(
        action_name,
        {"count": 0, "value": 0.0, "best_reward": 0.0},
    )
    stats["count"] = int(stats.get("count", 0)) + 1
    old_value = float(stats.get("value", 0.0))
    alpha = 0.18
    stats["value"] = old_value + alpha * (float(reward) - old_value)
    stats["best_reward"] = max(float(stats.get("best_reward", 0.0)), float(reward))


def circular_delta_angle(value, base):
    return ((float(value) - float(base) + math.pi) % (2 * math.pi)) - math.pi


def normalized_param_delta(params, base_params, name):
    if name == "start_angle":
        raw_delta = circular_delta_angle(params[name], base_params[name])
    else:
        raw_delta = float(params[name]) - float(base_params[name])

    scale = PARAM_ANALYSIS[name]["scale"]
    return clamp(raw_delta / scale, -1.0, 1.0)


def update_param_analysis(state, params, base_params, score, previous_best, reward, valid_score):
    if not valid_score:
        state["last_analysis"] = "점수 인식 실패"
        return

    params = sanitize_params(params)
    base_params = sanitize_params(base_params)
    reward = float(reward)
    alpha = 0.16
    parts = []

    for name in PARAM_ANALYSIS:
        delta = normalized_param_delta(params, base_params, name)
        if abs(delta) < 0.002:
            continue

        effect = state["param_effects"].setdefault(
            name,
            {"count": 0, "direction": 0.0, "good": 0, "bad": 0},
        )
        effect["count"] = int(effect.get("count", 0)) + 1
        old_direction = float(effect.get("direction", 0.0))
        sample = delta * reward
        effect["direction"] = clamp(old_direction + alpha * (sample - old_direction), -1.0, 1.0)

        if reward > 0:
            effect["good"] = int(effect.get("good", 0)) + 1
        elif reward < 0:
            effect["bad"] = int(effect.get("bad", 0)) + 1

        direction_word = "증가" if delta > 0 else "감소"
        parts.append((abs(sample), f"{name} {direction_word}"))

    outcome = "좋음" if reward > 0 else "나쁨"
    score_text = f"점수={score:.3f}, 이전 최고={previous_best:.3f}"
    if parts:
        parts.sort(reverse=True)
        reason_text = ", ".join(text for _, text in parts[:3])
        state["last_analysis"] = f"{outcome}: {score_text}; 주요 변화: {reason_text}"
    else:
        state["last_analysis"] = f"{outcome}: {score_text}; 의미 있는 파라미터 변화 없음"


def apply_param_guidance(params, state, strength):
    guided = sanitize_params(params)
    guidance_strength = clamp(float(strength) * 0.45, 0.03, 0.65)

    for name, meta in PARAM_ANALYSIS.items():
        effect = state.get("param_effects", {}).get(name, {})
        direction = float(effect.get("direction", 0.0))
        count = int(effect.get("count", 0))

        if count < 3 or abs(direction) < 0.03:
            continue

        nudge = direction * meta["nudge"] * guidance_strength
        if name in ("cx_offset", "cy_offset", "radius_offset"):
            guided[name] = int(round(guided[name] + nudge))
        else:
            guided[name] = float(guided[name] + nudge)

    return sanitize_params(guided)


def push_param_direction(state, name, sample, alpha=0.08):
    if name not in PARAM_ANALYSIS:
        return

    effect = state["param_effects"].setdefault(
        name,
        {"count": 0, "direction": 0.0, "good": 0, "bad": 0},
    )
    effect["count"] = int(effect.get("count", 0)) + 1
    old_direction = float(effect.get("direction", 0.0))
    effect["direction"] = clamp(old_direction + alpha * (float(sample) - old_direction), -1.0, 1.0)


def update_shape_guidance(state, shape):
    if not shape or not shape.get("ok"):
        state["last_shape_analysis"] = shape.get("text", "형태 분석 불가") if shape else "형태 분석 불가"
        return

    state["last_shape_analysis"] = shape["text"]

    center_dx = float(shape.get("center_dx", 0.0))
    center_dy = float(shape.get("center_dy", 0.0))
    radius_error = float(shape.get("radius_error", 0.0))
    coverage = float(shape.get("coverage", 1.0))

    push_param_direction(state, "cx_offset", clamp(-center_dx / 35.0, -1.0, 1.0))
    push_param_direction(state, "cy_offset", clamp(-center_dy / 35.0, -1.0, 1.0))
    push_param_direction(state, "radius_offset", clamp(-radius_error / 25.0, -1.0, 1.0))

    if coverage < 0.85:
        push_param_direction(state, "draw_duration", 0.35)


def reward_from_score(score, previous_best, accepted):
    if score is None:
        return -0.60

    score = float(score)
    previous_best = float(previous_best)
    improvement = score - previous_best

    if score >= 98.0:
        base_reward = 1.20
    elif score >= 97.0:
        base_reward = 0.70
    elif score > 92.0:
        base_reward = (score - 94.5) / 10.0
    elif score > 90.0:
        base_reward = -1.10
    else:
        base_reward = -1.80

    if accepted:
        return base_reward + 1.00 + max(0.0, improvement) / 5.0

    relative_reward = 0.0
    if previous_best > 0:
        relative_reward = clamp(improvement / 10.0, -0.35, 0.25)

    return clamp(base_reward + relative_reward, -2.20, 1.50)


def choose_next_params(trial, best_score, best_params, no_improve_count, rl_state=None):
    if trial == 0 and best_score < 0:
        return default_params(), "default", None

    if rl_state is not None:
        if best_score >= 0 and no_improve_count < len(local_search_order()) * 2:
            return choose_local_search_params(best_params, rl_state)

        action = choose_rl_action(rl_state, no_improve_count)
        params = mutate_params(best_params, action["strength"])
        params = apply_param_guidance(params, rl_state, action["strength"])
        return params, action["name"], action["name"]

    if no_improve_count < 8:
        strength = 0.22
        mode = "미세조정"
    elif no_improve_count < 20:
        strength = 0.50
        mode = "중간탐색"
    elif no_improve_count < 40:
        strength = 0.90
        mode = "넓은탐색"
    else:
        strength = 1.35
        mode = "탈출탐색"

    if random.random() < 0.12:
        strength = max(strength, 1.50)
        mode = "큰변형"

    return mutate_params(best_params, strength), mode, None


# ============================================================
# 시작점 계산 + 원 그리기
# ============================================================

def calc_start_point(cx, cy, r, x_scale, y_scale, start_angle, start_radial_offset, start_tangent_offset):
    """
    start_radial_offset:
        원 테두리 기준 안쪽/바깥쪽 이동. 음수면 안쪽, 양수면 바깥쪽.

    start_tangent_offset:
        원 진행 방향 기준 앞/뒤 이동.
    """
    rr = r + start_radial_offset

    radial_x = math.cos(start_angle) * x_scale
    radial_y = math.sin(start_angle) * y_scale

    tangent_x = -math.sin(start_angle) * x_scale
    tangent_y = math.cos(start_angle) * y_scale

    tangent_len = math.sqrt(tangent_x ** 2 + tangent_y ** 2)
    if tangent_len <= 0:
        tangent_len = 1.0

    tangent_x /= tangent_len
    tangent_y /= tangent_len

    x = cx + radial_x * rr + tangent_x * start_tangent_offset
    y = cy + radial_y * rr + tangent_y * start_tangent_offset

    return int(round(x)), int(round(y))


def build_circle_points(config, params):
    p = sanitize_params(params)

    cx, cy = config["circle_center"]
    base_r = config["circle_radius"]

    cx = cx + p["cx_offset"]
    cy = cy + p["cy_offset"]
    r = base_r + p["radius_offset"]

    x_scale = p["x_scale"]
    y_scale = p["y_scale"]
    start_angle = p["start_angle"]
    close_extra = p["close_extra"]
    point_count = p["point_count"]

    total_angle = 2 * math.pi * (1.0 + close_extra)
    points = []

    for i in range(point_count):
        t = i / max(point_count - 1, 1)
        angle = start_angle + total_angle * t

        x = cx + math.cos(angle) * r * x_scale
        y = cy + math.sin(angle) * r * y_scale
        points.append((x, y))

    return points


def draw_circle(config, params):
    """
    순서:
    1. 튜닝된 시작 좌표로 이동
    2. 좌클릭 누름
    3. 원 경로를 따라 이동
    4. 좌클릭 해제
    """
    raw_points = build_circle_points(config, params)

    points = [(int(round(x)), int(round(y))) for x, y in raw_points]

    if len(points) < 2:
        print("그릴 점이 너무 적습니다.")
        return False

    p = sanitize_params(params)
    unsafe_points = [(x, y) for x, y in points if is_failsafe_corner(x, y)]
    if unsafe_points:
        print(f"화면 모서리 안전장치 좌표를 건너뜁니다: {unsafe_points[0]}")
        print("원이 화면 모서리에 너무 가까우면 다시 보정하세요.")
        return False

    total_duration = max(0.15, min(float(p["draw_duration"]), 4.60))
    step_sleep = total_duration / max(len(points) - 1, 1)
    step_sleep = max(step_sleep, 0.001)

    first_x, first_y = points[0]

    pyautogui.moveTo(first_x, first_y, duration=0)
    time.sleep(0.03)

    pyautogui.mouseDown(button="left")

    try:
        for x, y in points[1:]:
            pyautogui.moveTo(x, y, duration=0)
            time.sleep(step_sleep)
    finally:
        pyautogui.mouseUp(button="left")

    return True


def click_retry(config):
    x, y = config["retry_button"]
    pyautogui.click(x, y)


# ============================================================
# 저장
# ============================================================

def ensure_log_header():
    expected = ",".join(LOG_FIELDNAMES)

    if not os.path.exists(LOG_PATH) or os.path.getsize(LOG_PATH) == 0:
        return False

    with open(LOG_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return False

    if rows[0] == LOG_FIELDNAMES:
        return True

    rows[0] = LOG_FIELDNAMES
    with open(LOG_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"로그 헤더를 현재 형식으로 정리했습니다: {expected}")
    return True


def save_log(row):
    file_exists = ensure_log_header()

    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDNAMES)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def load_best_data():
    if not os.path.exists(BEST_PATH):
        return {
            "best_score": -1.0,
            "params": None,
            "top_candidates": [],
        }

    try:
        with open(BEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {
            "best_score": -1.0,
            "params": None,
            "top_candidates": [],
        }

    data.setdefault("best_score", -1.0)
    data.setdefault("params", None)
    data.setdefault("top_candidates", [])
    if not data["top_candidates"] and data.get("params") is not None:
        data["top_candidates"] = [{
            "score": float(data.get("best_score", -1.0)),
            "params": sanitize_params(data.get("params")),
            "saved_at": data.get("saved_at", ""),
        }]
    return data


def save_best_data(data):
    with open(BEST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def record_candidate(score, params):
    score = float(score)
    params = sanitize_params(params)
    data = load_best_data()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    candidates = []
    for item in data.get("top_candidates", []):
        try:
            candidates.append({
                "score": float(item.get("score", -1.0)),
                "params": sanitize_params(item.get("params")),
                "saved_at": item.get("saved_at", now),
            })
        except Exception:
            continue

    candidates.append({
        "score": score,
        "params": params,
        "saved_at": now,
    })
    candidates.sort(key=lambda item: item["score"], reverse=True)

    unique = []
    seen = set()
    for item in candidates:
        key = json.dumps(item["params"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= TOP_CANDIDATE_LIMIT:
            break

    data["top_candidates"] = unique

    if score > float(data.get("best_score", -1.0)):
        data["best_score"] = score
        data["params"] = params
        data["saved_at"] = now

    save_best_data(data)


def save_best(score, params):
    record_candidate(score, params)


def load_best():
    old_best = load_best_data()
    try:
        params = old_best.get("params")
        if params is None:
            return {"score": -1.0, "params": None}
        return {
            "score": float(old_best.get("best_score", -1.0)),
            "params": sanitize_params(params),
        }
    except Exception:
        return {"score": -1.0, "params": None}


# ============================================================
# 자동 튜닝
# ============================================================

def verify_score_candidate(config, params, initial_score):
    scores = [float(initial_score)]

    needs_verify = (
        initial_score >= VERIFY_SCORE_THRESHOLD
        or initial_score <= LOW_SCORE_VERIFY_THRESHOLD
    )
    if not needs_verify:
        return float(initial_score), scores

    reason = "높은 점수" if initial_score >= VERIFY_SCORE_THRESHOLD else "낮은 점수"
    print(
        f"{reason} 검증 대상입니다: {initial_score:.3f}점. "
        f"같은 파라미터로 {VERIFY_REPEAT_COUNT}회 추가 확인합니다."
    )

    for i in range(VERIFY_REPEAT_COUNT):
        try:
            click_retry(config)
            time.sleep(config["ready_wait_sec"])

            ok = draw_circle(config, params)
            if not ok:
                print(f"검증 {i + 1}회차: 그리기 실패")
                continue

            time.sleep(config["result_wait_sec"])
            verified_score = read_score(config, debug=False)
            if verified_score is None:
                print(f"검증 {i + 1}회차: 점수 인식 실패")
                continue

            verified_score = float(verified_score)
            scores.append(verified_score)
            print(f"검증 {i + 1}회차 점수: {verified_score:.3f}")
        except pyautogui.FailSafeException:
            raise
        except Exception as e:
            print(f"검증 {i + 1}회차 실패: {type(e).__name__} - {e}")

    averaged = sum(scores) / len(scores)
    print(f"검증 평균 점수: {averaged:.3f} / 개별 점수: {scores}")
    return averaged, scores


HILL_DIRECTIONS = [
    ("위", 0, -1),
    ("아래", 0, 1),
    ("왼쪽", -1, 0),
    ("오른쪽", 1, 0),
    ("왼쪽 위", -1, -1),
    ("오른쪽 위", 1, -1),
    ("왼쪽 아래", -1, 1),
    ("오른쪽 아래", 1, 1),
]


def fixed_radius_offset():
    if FIXED_DRAW_RADIUS is None:
        return 0

    config = load_config()
    return FIXED_DRAW_RADIUS - int(config["circle_radius"])


def calibrated_start_angle():
    try:
        config = load_config()
        return float(config.get("start_angle", 0.0)) % (2 * math.pi)
    except Exception:
        return 0.0


def make_position_params(cx_offset, cy_offset, base_params=None, preserve_move_count=True):
    params = sanitize_params(base_params if base_params is not None else default_params())
    params["cx_offset"] = int(cx_offset)
    params["cy_offset"] = int(cy_offset)
    params["radius_offset"] = fixed_radius_offset()
    params["start_angle"] = calibrated_start_angle()
    params["draw_duration"] = TARGET_DRAW_DURATION_SEC
    if not preserve_move_count:
        params["point_count"] = FIXED_POINT_COUNT
    return sanitize_params(params)


def make_move_count_params(base_params, move_count):
    params = sanitize_params(base_params)
    params["point_count"] = int(move_count) + 1
    return sanitize_params(params)


def move_count_candidates(current_params):
    current_moves = int(sanitize_params(current_params)["point_count"]) - 1
    result = []
    seen = set()

    for delta in MOVE_COUNT_SEARCH_DELTAS:
        move_count = int(round(clamp(
            current_moves + delta,
            MIN_MOUSE_MOVES_PER_TURN,
            MAX_MOUSE_MOVES_PER_TURN,
        )))
        if move_count == current_moves or move_count in seen:
            continue
        seen.add(move_count)
        direction_text = "증가" if delta > 0 else "감소"
        result.append((move_count, f"이동횟수 {direction_text}({move_count}회)"))

    return result


def measure_circle_score(config, params, label):
    ok = draw_circle(config, params)
    if not ok:
        print(f"{label}: 그리기 실패")
        return None

    time.sleep(config["result_wait_sec"])
    score = read_score(config, debug=False)
    if score is None:
        print(f"{label}: 점수 인식 실패")
        return None

    score = float(score)
    actual_radius = int(config["circle_radius"] + sanitize_params(params)["radius_offset"])
    print(
        f"{label}: {score:.3f}점 "
        f"(cx={params['cx_offset']}, cy={params['cy_offset']}, "
        f"r={actual_radius}, moves={params['point_count'] - 1})"
    )
    return score


def prepare_next_attempt(config):
    click_retry(config)
    time.sleep(config["ready_wait_sec"])


def run_tuning(trials):
    config = load_config()
    best = load_best()

    if best["params"] is None:
        current_params = make_position_params(0, 0, preserve_move_count=False)
        best_score = -1.0
        best_params = sanitize_params(current_params)
        print("저장된 최고값 없음. 기준점 (0, 0)에서 시작합니다.")
    else:
        current_params = make_position_params(
            best["params"].get("cx_offset", 0),
            best["params"].get("cy_offset", 0),
            best["params"],
            preserve_move_count=False,
        )
        best_score = -1.0
        best_params = sanitize_params(current_params)
        print("기존 최고 파라미터의 위치만 시작 기준점으로 사용합니다.")
        print("이동 횟수는 저장값을 쓰지 않고 60Hz 기준 기본값으로 초기화합니다.")
        print("측정 반지름 기준의 최고점은 첫 측정부터 새로 계산합니다.")
        print(best_params)

    print()
    print("=== 1픽셀 8방향 + 이동 횟수 탐색 튜닝 시작 v3 ===")
    print(f"반지름은 보정된 측정값 {config['circle_radius']}px를 사용합니다.")
    print("방식: 기준점을 1회 측정한 뒤, 상하좌우와 대각선 1px 후보를 각각 측정합니다.")
    print("8개 후보 중 점수가 가장 높은 방향으로 기준점을 옮기고 같은 과정을 반복합니다.")
    print("8방향이 모두 낮으면 같은 기준점에서 이동 횟수를 늘렸다가 줄이며 비교합니다.")
    print("기준점은 매 라운드 다시 측정합니다.")
    print("반복 횟수는 개별 그리기 횟수가 아니라 탐색 라운드 수입니다.")
    print(
        f"60Hz 기준: {TARGET_DRAW_DURATION_SEC:.1f}초 동안 "
        f"{MOUSE_MOVES_PER_TURN}회 이동합니다."
    )
    print("이동 횟수 후보 순서: 240회/300회/180회/360회")
    print(f"검토 방향 {len(HILL_DIRECTIONS)}개: " + ", ".join(name for name, _, _ in HILL_DIRECTIONS))
    print(f"한 바퀴 마우스 이동 횟수: {MOUSE_MOVES_PER_TURN}회")
    print("중지: Ctrl + C")
    print("긴급 중지: 마우스를 화면 왼쪽 위 모서리로 이동")
    print("브라우저 창 위치, 크기, 스크롤 위치를 바꾸면 안 됩니다.")
    print()
    print("3초 후 시작합니다.")
    time.sleep(3)

    trial = 0
    round_index = 0
    no_improve_count = 0

    try:
        prepare_next_attempt(config)

        while round_index < trials:
            print()
            print(
                f"--- 탐색 라운드 {round_index} / 기준점 "
                f"cx={current_params['cx_offset']}, cy={current_params['cy_offset']} ---"
            )

            current_score = measure_circle_score(config, current_params, f"[{trial}] 기준점")
            current_valid = current_score is not None
            if current_score is None:
                current_score = 0.0

            accepted = False
            if current_valid:
                record_candidate(current_score, current_params)
                if current_score > best_score:
                    best_score = current_score
                    best_params = sanitize_params(current_params)
                    save_best(best_score, best_params)
                    accepted = True
                    no_improve_count = 0
                    print(f"최고점 갱신: {best_score:.3f}")
                else:
                    no_improve_count += 1
            else:
                no_improve_count += 1

            save_log({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "trial": trial,
                "mode": "기준점",
                "score": current_score,
                "best_score_after_trial": best_score,
                "accepted": accepted,
                "no_improve_count": no_improve_count,
                **sanitize_params(current_params),
            })
            trial += 1

            candidates = []
            for direction_name, dx, dy in HILL_DIRECTIONS:
                prepare_next_attempt(config)
                candidate_params = make_position_params(
                    current_params["cx_offset"] + dx,
                    current_params["cy_offset"] + dy,
                    current_params,
                )
                score = measure_circle_score(config, candidate_params, f"[{trial}] {direction_name}")
                valid_score = score is not None
                if score is None:
                    score = 0.0

                accepted = False
                if valid_score:
                    record_candidate(score, candidate_params)
                    candidates.append((score, direction_name, candidate_params))
                    if score > best_score:
                        best_score = score
                        best_params = sanitize_params(candidate_params)
                        save_best(best_score, best_params)
                        accepted = True
                        no_improve_count = 0
                        print(f"최고점 갱신: {best_score:.3f}")
                    else:
                        no_improve_count += 1
                else:
                    no_improve_count += 1

                save_log({
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "trial": trial,
                    "mode": f"방향탐색:{direction_name}",
                    "score": score,
                    "best_score_after_trial": best_score,
                    "accepted": accepted,
                    "no_improve_count": no_improve_count,
                    **sanitize_params(candidate_params),
                })
                trial += 1

            if not candidates:
                print("유효한 방향 후보 점수가 없어 탐색을 종료합니다.")
                break

            candidates.sort(key=lambda item: item[0], reverse=True)
            candidate_score, direction_name, candidate_params = candidates[0]

            if candidate_score <= current_score:
                print(
                    "8방향 후보가 기준점보다 높지 않습니다. "
                    f"현재 기준점 점수: {current_score:.3f}점"
                )

                move_candidates = []
                for move_count, label in move_count_candidates(current_params):
                    prepare_next_attempt(config)
                    move_params = make_move_count_params(current_params, move_count)
                    score = measure_circle_score(config, move_params, f"[{trial}] {label}")
                    valid_score = score is not None
                    if score is None:
                        score = 0.0

                    accepted = False
                    if valid_score:
                        record_candidate(score, move_params)
                        move_candidates.append((score, label, move_params))
                        if score > best_score:
                            best_score = score
                            best_params = sanitize_params(move_params)
                            save_best(best_score, best_params)
                            accepted = True
                            no_improve_count = 0
                            print(f"최고점 갱신: {best_score:.3f}")
                        else:
                            no_improve_count += 1
                    else:
                        no_improve_count += 1

                    save_log({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "trial": trial,
                        "mode": f"이동횟수탐색:{label}",
                        "score": score,
                        "best_score_after_trial": best_score,
                        "accepted": accepted,
                        "no_improve_count": no_improve_count,
                        **sanitize_params(move_params),
                    })
                    trial += 1

                if move_candidates:
                    move_candidates.sort(key=lambda item: item[0], reverse=True)
                    move_score, move_label, move_params = move_candidates[0]
                    if move_score > current_score:
                        current_params = sanitize_params(move_params)
                        print(
                            f"기준점 유지, 이동 횟수 변경: {move_label} "
                            f"(후보 {move_score:.3f}점)"
                        )
                    else:
                        print("이동 횟수 후보도 기준점보다 높지 않아 현재 설정을 유지합니다.")
            else:
                current_params = sanitize_params(candidate_params)
                print(
                    f"기준점 이동: {direction_name} 방향 "
                    f"(후보 {candidate_score:.3f}점)"
                )

            round_index += 1
            prepare_next_attempt(config)

    except KeyboardInterrupt:
        print()
        print("사용자 중지.")
    except pyautogui.FailSafeException:
        print_failsafe_message()
        print()
        print("긴급 정지: 마우스가 화면 왼쪽 위 모서리로 이동했습니다.")

    print()
    print("=== 튜닝 종료 ===")
    print(f"최고점: {best_score}")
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
    except pyautogui.FailSafeException:
        print_failsafe_message()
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


def test_detect_circle():
    print("초기 화면을 띄워두세요. 3초 후 원 자동 검출만 테스트합니다.")
    time.sleep(3)
    center, radius, start_angle = detect_circle_auto(debug=True)
    print(
        f"테스트 결과: center={center}, radius={radius}, "
        f"start_angle={math.degrees(start_angle):.1f}도"
    )


def test_draw_once():
    config = load_config()
    params = make_position_params(0, 0, preserve_move_count=False)

    print("3초 후 기본 원을 1회 그립니다.")
    print("초기 화면을 띄워두세요.")
    time.sleep(3)

    draw_circle(config, params)
    time.sleep(config["result_wait_sec"])

    score = read_score(config, debug=True)
    print(f"이번 점수: {score}")


def replay_best():
    config = load_config()

    if not os.path.exists(BEST_PATH):
        raise FileNotFoundError(f"{BEST_PATH} 파일이 없습니다. 먼저 자동 튜닝을 실행하세요.")

    with open(BEST_PATH, "r", encoding="utf-8") as f:
        best = json.load(f)

    params = sanitize_params(best["params"])

    print(f"저장된 최고점: {best['best_score']}")
    print("3초 후 최고 파라미터로 1회 다시 그립니다.")
    time.sleep(3)

    draw_circle(config, params)
    time.sleep(config["result_wait_sec"])

    score = read_score(config, debug=True)
    print(f"이번 점수: {score}")


def reset_best():
    removed = False

    if os.path.exists(BEST_PATH):
        os.remove(BEST_PATH)
        print(f"{BEST_PATH} 삭제 완료.")
        removed = True

    if os.path.exists(RL_PATH):
        os.remove(RL_PATH)
        print(f"{RL_PATH} 삭제 완료.")
        removed = True

    if not removed:
        print("저장된 최고값/학습 데이터 파일이 없습니다.")


# ============================================================
# 메뉴
# ============================================================

def action_label(name):
    labels = {
        "rl_tiny": "아주 미세 탐색",
        "rl_fine": "미세 탐색",
        "rl_mid": "중간 탐색",
        "rl_wide": "넓은 탐색",
        "rl_escape": "탈출 탐색",
    }
    return labels.get(name, name)


def param_label(name):
    labels = {
        "cx_offset": "중심 X",
        "cy_offset": "중심 Y",
        "radius_offset": "반지름",
        "start_angle": "시작 각도",
        "draw_duration": "그리기 시간",
    }
    return labels.get(name, name)


def korean_analysis_text(text):
    if not text:
        return "아직 없음"

    replacements = [
        ("good:", "좋음:"),
        ("bad:", "나쁨:"),
        ("score=", "점수="),
        ("prev_best=", "이전 최고="),
        ("main changes:", "주요 변화:"),
        ("no meaningful param change", "의미 있는 파라미터 변화 없음"),
        ("score read failed", "점수 인식 실패"),
        ("shape unavailable", "형태 분석 불가"),
        ("drawn line not detected", "그려진 선을 찾지 못했습니다"),
        ("circle fit failed", "원 피팅에 실패했습니다"),
        ("shape looks balanced", "형태가 균형 잡혀 보임"),
        ("median_abs_error=", "중앙 절대 오차="),
        ("pixels=", "검출 픽셀="),
        ("center drift", "중심 이동"),
        ("radius large by", "반지름이 큼:"),
        ("radius small by", "반지름이 작음:"),
        ("line mostly outside by", "선이 주로 원 바깥에 있음:"),
        ("line mostly inside by", "선이 주로 원 안쪽에 있음:"),
        ("coverage", "선 검출 범위"),
        ("missing near", "비어 있는 구간"),
        ("cx_offset", "중심 X"),
        ("cy_offset", "중심 Y"),
        ("radius_offset", "반지름"),
        ("start_angle", "시작 각도"),
        ("draw_duration", "그리기 시간"),
        (" up", " 증가"),
        (" down", " 감소"),
    ]

    result = str(text)
    for before, after in replacements:
        result = result.replace(before, after)
    return result


def print_learning_summary():
    state = load_rl_state()

    print()
    print("=== 현재 학습 상태 ===")

    if os.path.exists(BEST_PATH):
        best = load_best()
        print(f"저장된 최고점: {best['score']}")
        if best["params"] is not None:
            params = sanitize_params(best["params"])
            print(
                "최고 파라미터: "
                f"cx={params['cx_offset']}, cy={params['cy_offset']}, "
                f"r={params['radius_offset']}, angle={params['start_angle']:.3f}, "
                f"duration={params['draw_duration']:.3f}"
            )
    else:
        print("저장된 최고점이 없습니다.")

    print()
    print("[탐색 행동 성과]")
    data = load_best_data()
    candidates = data.get("top_candidates", [])
    if candidates:
        print()
        print("[상위 후보]")
        for i, item in enumerate(candidates[:TOP_CANDIDATE_LIMIT], start=1):
            params = sanitize_params(item.get("params"))
            print(
                f"{i}. {float(item.get('score', -1.0)):.3f}점 "
                f"(cx={params['cx_offset']}, cy={params['cy_offset']}, "
                f"r={params['radius_offset']}, angle={params['start_angle']:.3f}, "
                f"duration={params['draw_duration']:.3f})"
            )

    action_rows = []
    for action in RL_ACTIONS:
        name = action["name"]
        stats = state["actions"].get(name, {})
        action_rows.append((
            float(stats.get("value", 0.0)),
            name,
            int(stats.get("count", 0)),
            float(stats.get("best_reward", 0.0)),
        ))

    for value, name, count, best_reward in sorted(action_rows, reverse=True):
        print(
            f"- {action_label(name)}: "
            f"시도 {count}회, 평균 보상 {value:+.3f}, 최고 보상 {best_reward:+.3f}"
        )

    print()
    print("[파라미터 방향 분석]")
    any_effect = False
    for name, stats in state.get("param_effects", {}).items():
        count = int(stats.get("count", 0))
        direction = float(stats.get("direction", 0.0))
        if count <= 0:
            continue
        any_effect = True
        if direction > 0.03:
            direction_text = "늘리는 쪽"
        elif direction < -0.03:
            direction_text = "줄이는 쪽"
        else:
            direction_text = "뚜렷한 방향 없음"
        print(
            f"- {param_label(name)}: {direction_text} "
            f"(강도 {direction:+.3f}, 관측 {count}회)"
        )

    if not any_effect:
        print("- 아직 누적된 파라미터 분석이 없습니다.")

    search = state.get("local_search", {})
    order = local_search_order()
    idx = int(search.get("index", 0)) % len(order)
    next_name, next_direction = order[idx]
    print()
    print("[로컬 탐색]")
    print(
        "다음 단계: "
        f"{param_label(next_name)} {'증가' if next_direction > 0 else '감소'}"
    )

    print()
    print("[최근 분석]")
    print(f"점수 기반: {korean_analysis_text(state.get('last_analysis'))}")
    print(f"형태 기반: {korean_analysis_text(state.get('last_shape_analysis'))}")

    print()
    print("[점수 보상 기준]")
    print("- 98점 이상: 강한 좋은 보상")
    print("- 97점 이상: 좋은 보상")
    print("- 92~97점: 중립 또는 약한 보상")
    print("- 90~92점: 나쁜 보상")
    print("- 90점 이하: 강한 나쁜 보상")


def interactive_menu():
    while True:
        print()
        print("======================================")
        print(" 원 그리기 자동 튜닝기")
        print("======================================")
        print("1. Tesseract 테스트")
        print("2. 수동 좌표 보정")
        print("3. 점수 인식 테스트")
        print("4. 자동 튜닝 시작")
        print("5. 저장된 최고값으로 1회 실행")
        print("6. 기본 원 1회 그리기 테스트")
        print("7. 저장된 최고값 초기화")
        print("8. 원 자동 검출 보정")
        print("9. 원 자동 검출만 테스트")
        print("0. 종료")
        print()

        choice = input("번호를 선택하세요: ").strip()

        try:
            if choice == "1":
                test_tesseract()
                press_enter_to_continue()
            elif choice == "2":
                calibrate_manual()
                press_enter_to_continue()
            elif choice == "3":
                test_score_reading()
                press_enter_to_continue()
            elif choice == "4":
                n = input("반복 횟수 입력, 기본 200: ").strip()
                trials = int(n) if n else 200
                run_tuning(trials)
                press_enter_to_continue()
            elif choice == "5":
                replay_best()
                press_enter_to_continue()
            elif choice == "6":
                test_draw_once()
                press_enter_to_continue()
            elif choice == "7":
                reset_best()
                press_enter_to_continue()
            elif choice == "8":
                calibrate_auto_circle()
                press_enter_to_continue()
            elif choice == "9":
                test_detect_circle()
                press_enter_to_continue()
            elif choice == "0":
                return
            else:
                print("잘못된 선택입니다.")
                press_enter_to_continue()
        except pyautogui.FailSafeException:
            print_failsafe_message()
            press_enter_to_continue()
        except Exception as e:
            print()
            print("=== 오류 발생 ===")
            print(type(e).__name__)
            print(e)
            press_enter_to_continue()


# ============================================================
# 메인
# ============================================================

def interactive_menu():
    while True:
        print()
        print("======================================")
        print(" 원 그리기 자동 튜너")
        print("======================================")
        print("1. Tesseract 테스트")
        print("2. 수동 좌표 보정")
        print("3. 점수 인식 테스트")
        print("4. 자동 튜닝 시작")
        print("5. 저장된 최고값으로 1회 실행")
        print("6. 기본 원 1회 그리기 테스트")
        print("7. 저장된 최고값/학습 데이터 초기화")
        print("8. 원 자동 검출 보정")
        print("9. 원 자동 검출만 테스트")
        print("10. 현재 학습 상태 보기")
        print("0. 종료")
        print()

        choice = input("번호를 선택하세요: ").strip()

        try:
            if choice == "1":
                test_tesseract()
                press_enter_to_continue()
            elif choice == "2":
                calibrate_manual()
                press_enter_to_continue()
            elif choice == "3":
                test_score_reading()
                press_enter_to_continue()
            elif choice == "4":
                n = input("반복 횟수를 입력하세요. 기본값은 200입니다: ").strip()
                trials = int(n) if n else 200
                run_tuning(trials)
                press_enter_to_continue()
            elif choice == "5":
                replay_best()
                press_enter_to_continue()
            elif choice == "6":
                test_draw_once()
                press_enter_to_continue()
            elif choice == "7":
                reset_best()
                press_enter_to_continue()
            elif choice == "8":
                calibrate_auto_circle()
                press_enter_to_continue()
            elif choice == "9":
                test_detect_circle()
                press_enter_to_continue()
            elif choice == "10":
                print_learning_summary()
                press_enter_to_continue()
            elif choice == "0":
                return
            else:
                print("잘못된 선택입니다.")
                press_enter_to_continue()
        except pyautogui.FailSafeException:
            print_failsafe_message()
            press_enter_to_continue()
        except Exception as e:
            print()
            print("=== 오류 발생 ===")
            print(type(e).__name__)
            print(e)
            press_enter_to_continue()


def read_log_scores(limit=None):
    if not os.path.exists(LOG_PATH):
        return []

    scores = []
    with open(LOG_PATH, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            score = None
            for idx in (3, 2):
                if idx >= len(row):
                    continue
                try:
                    value = float(row[idx])
                except Exception:
                    continue
                if 0 <= value <= 100:
                    score = value
                    break
            if score is not None:
                scores.append(score)

    if limit is not None:
        return scores[-limit:]
    return scores


def print_score_trend(limit=30):
    scores = read_log_scores(limit=limit)

    print()
    print(f"=== 최근 {limit}회 점수 추세 ===")

    if not scores:
        print("표시할 점수 로그가 없습니다.")
        return

    avg = sum(scores) / len(scores)
    best = max(scores)
    worst = min(scores)
    first = scores[0]
    last = scores[-1]
    trend = last - first
    recent_10 = scores[-10:]
    recent_avg = sum(recent_10) / len(recent_10)

    print(f"개수: {len(scores)}")
    print(f"평균: {avg:.3f}")
    print(f"최근 10회 평균: {recent_avg:.3f}")
    print(f"최고/최저: {best:.3f} / {worst:.3f}")
    print(f"처음 대비 마지막 변화: {trend:+.3f}")
    print(f"97점 이상: {sum(s >= 97 for s in scores)}회")
    print(f"98점 이상: {sum(s >= 98 for s in scores)}회")
    print(f"90점 이하: {sum(s <= 90 for s in scores)}회")
    print("최근 점수:", ", ".join(f"{s:.3f}" for s in scores[-10:]))


def debug_shape_analysis():
    config = load_config()
    best = load_best()
    params = sanitize_params(best["params"] if best["params"] is not None else default_params())

    print()
    print("=== 형태 분석 디버그 ===")
    print("현재 화면에 결과 원이 보이는 상태에서 실행하세요.")
    print("debug_shape_region.png / debug_shape_mask.png 파일을 저장합니다.")

    result = analyze_drawn_circle(config, params, debug=True)
    print(f"형태 분석: {result['text']}")


def interactive_menu():
    while True:
        print()
        print("======================================")
        print(" 원 그리기 자동 튜너")
        print("======================================")
        print("1. Tesseract 테스트")
        print("2. 수동 좌표 보정")
        print("3. 점수 인식 테스트")
        print("4. 자동 튜닝 시작")
        print("5. 저장된 최고값으로 1회 실행")
        print("6. 기본 원 1회 그리기 테스트")
        print("7. 저장된 최고값/학습 데이터 초기화")
        print("8. 원 자동 검출 보정")
        print("9. 원 자동 검출만 테스트")
        print("10. 현재 학습 상태 보기")
        print("11. 형태 분석 디버그 이미지 저장")
        print("12. 최근 점수 추세 보기")
        print("0. 종료")
        print()

        choice = input("번호를 선택하세요: ").strip()

        try:
            if choice == "1":
                test_tesseract()
                press_enter_to_continue()
            elif choice == "2":
                calibrate_manual()
                press_enter_to_continue()
            elif choice == "3":
                test_score_reading()
                press_enter_to_continue()
            elif choice == "4":
                n = input("반복 횟수를 입력하세요. 기본값은 200입니다: ").strip()
                trials = int(n) if n else 200
                run_tuning(trials)
                press_enter_to_continue()
            elif choice == "5":
                replay_best()
                press_enter_to_continue()
            elif choice == "6":
                test_draw_once()
                press_enter_to_continue()
            elif choice == "7":
                reset_best()
                press_enter_to_continue()
            elif choice == "8":
                calibrate_auto_circle()
                press_enter_to_continue()
            elif choice == "9":
                test_detect_circle()
                press_enter_to_continue()
            elif choice == "10":
                print_learning_summary()
                press_enter_to_continue()
            elif choice == "11":
                debug_shape_analysis()
                press_enter_to_continue()
            elif choice == "12":
                n = input("최근 몇 회를 볼까요? 기본값은 30입니다: ").strip()
                limit = int(n) if n else 30
                print_score_trend(limit=limit)
                press_enter_to_continue()
            elif choice == "0":
                return
            else:
                print("잘못된 선택입니다.")
                press_enter_to_continue()
        except pyautogui.FailSafeException:
            print_failsafe_message()
            press_enter_to_continue()
        except Exception as e:
            print()
            print("=== 오류 발생 ===")
            print(type(e).__name__)
            print(e)
            press_enter_to_continue()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--calibrate", action="store_true", help="수동 좌표 보정")
    parser.add_argument("--auto-calibrate", action="store_true", help="원 자동 검출 보정")
    parser.add_argument("--detect-circle", action="store_true", help="원 자동 검출만 테스트")
    parser.add_argument("--trials", type=int, default=None, help="자동 튜닝 반복 횟수")
    parser.add_argument("--test-score", action="store_true", help="점수 OCR 테스트")
    parser.add_argument("--test-tesseract", action="store_true", help="Tesseract 설치 테스트")
    parser.add_argument("--replay-best", action="store_true", help="저장된 최고 파라미터로 1회 실행")
    parser.add_argument("--test-draw", action="store_true", help="기본 원 1회 그리기 테스트")
    parser.add_argument("--reset-best", action="store_true", help="저장된 최고값 초기화")

    parser.add_argument("--learning-summary", action="store_true", help="현재 학습 상태 보기")
    parser.add_argument("--shape-debug", action="store_true", help="형태 분석 디버그 이미지 저장")
    parser.add_argument("--score-trend", type=int, default=None, help="최근 N회 점수 추세 보기")

    args = parser.parse_args()

    if len(sys.argv) == 1:
        interactive_menu()
        return

    if args.test_tesseract:
        test_tesseract()
    elif args.calibrate:
        calibrate_manual()
    elif args.auto_calibrate:
        calibrate_auto_circle()
    elif args.detect_circle:
        test_detect_circle()
    elif args.test_score:
        test_score_reading()
    elif args.replay_best:
        replay_best()
    elif args.test_draw:
        test_draw_once()
    elif args.reset_best:
        reset_best()
    elif args.learning_summary:
        print_learning_summary()
    elif args.shape_debug:
        debug_shape_analysis()
    elif args.score_trend is not None:
        print_score_trend(limit=args.score_trend)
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
