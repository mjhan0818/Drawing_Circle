import math
import time
import ctypes
import itertools
import keyboard
import cv2
import numpy as np
import easyocr
from PIL import ImageGrab
from ctypes import wintypes

# ================= 설정 =================

BASE_RADIUS = 175
DURATION = 4.55
STEPS = 1800

# 튜닝 범위
X_OFFSETS = range(-12, 13, 3)
Y_OFFSETS = range(-12, 13, 3)
R_OFFSETS = range(-12, 13, 2)

# 결과 대기 시간
RESULT_WAIT = 1.2

# 다시 그리기 버튼 위치 보정용
# 화면에서 노란 "다시 그리기" 버튼 중앙을 한 번 자동으로 추정함
RETRY_BUTTON_TEXT_Y_RATIO = 0.94

# ================= Windows API =================

user32 = ctypes.WinDLL("user32", use_last_error=True)

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]

class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]

class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", INPUT_UNION),
    ]

def screen_size():
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

def send_mouse(flags, x=None, y=None):
    sw, sh = screen_size()

    if x is not None and y is not None:
        dx = int(x * 65535 / (sw - 1))
        dy = int(y * 65535 / (sh - 1))
        flags |= MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
    else:
        dx = 0
        dy = 0

    extra = ctypes.c_ulong(0)

    inp = INPUT()
    inp.type = 0
    inp.union.mi = MOUSEINPUT(dx, dy, 0, flags, 0, ctypes.pointer(extra))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def move_to(x, y):
    send_mouse(0, x, y)

def mouse_down():
    send_mouse(MOUSEEVENTF_LEFTDOWN)

def mouse_up():
    send_mouse(MOUSEEVENTF_LEFTUP)

def click(x, y):
    move_to(x, y)
    time.sleep(0.05)
    mouse_down()
    time.sleep(0.05)
    mouse_up()

def get_cursor_pos():
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y

# ================= 원 그리기 =================

def draw_circle(cx, cy, radius):
    start_x = cx
    start_y = cy - radius

    move_to(start_x, start_y)
    time.sleep(0.08)

    mouse_down()

    start = time.perf_counter()

    for i in range(STEPS + 1):
        angle = math.radians((i * 360 / STEPS) - 90)

        x = round(cx + math.cos(angle) * radius)
        y = round(cy + math.sin(angle) * radius)

        move_to(x, y)

        target = start + ((i + 1) * DURATION / STEPS)
        while time.perf_counter() < target:
            pass

    mouse_up()

# ================= 점수 OCR =================

reader = easyocr.Reader(["ko", "en"], gpu=False)

def read_score():
    img = ImageGrab.grab()
    arr = np.array(img)

    h, w = arr.shape[:2]

    # 결과 점수는 보통 상단 중앙에 있음
    crop = arr[
        int(h * 0.10):int(h * 0.35),
        int(w * 0.25):int(w * 0.75)
    ]

    # 파란 글자 강조
    bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(
        hsv,
        np.array([90, 80, 80]),
        np.array([130, 255, 255])
    )

    blue_only = cv2.bitwise_and(crop, crop, mask=blue_mask)

    result = reader.readtext(blue_only, detail=0)

    candidates = []

    for text in result:
        cleaned = text.replace("점", "").replace(" ", "").replace(",", ".")
        for part in cleaned.split():
            try:
                candidates.append(float(part))
            except:
                pass

        # 전체 문자열에서 숫자만 추출
        import re
        nums = re.findall(r"\d+(?:\.\d+)?", cleaned)
        for n in nums:
            try:
                candidates.append(float(n))
            except:
                pass

    if not candidates:
        return None

    return max(candidates)

# ================= 다시 그리기 버튼 탐색 =================

def find_retry_button():
    img = ImageGrab.grab()
    arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # 노란 버튼 검출
    yellow_mask = cv2.inRange(
        hsv,
        np.array([20, 80, 120]),
        np.array([40, 255, 255])
    )

    contours, _ = cv2.findContours(
        yellow_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best = None
    best_area = 0

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h

        if area > best_area and w > 100 and h > 40:
            best_area = area
            best = (x + w // 2, y + h // 2)

    return best

# ================= 튜닝기 =================

base_center = None
best_score = -1
best_params = None

def run_tuner():
    global best_score, best_params

    if base_center is None:
        print("먼저 공 중심에 마우스를 올리고 F8을 누르세요.")
        return

    retry_pos = find_retry_button()

    if retry_pos is None:
        print("다시 그리기 버튼을 찾지 못했습니다. 결과 화면에서 시작하지 말고, 그리기 화면에서 시작하세요.")
        return

    print(f"다시 그리기 버튼 위치: {retry_pos}")
    print("자동 튜닝 시작")

    tests = list(itertools.product(X_OFFSETS, Y_OFFSETS, R_OFFSETS))

    for idx, (xo, yo, ro) in enumerate(tests, start=1):
        cx = base_center[0] + xo
        cy = base_center[1] + yo
        radius = BASE_RADIUS + ro

        print(f"[{idx}/{len(tests)}] x={xo}, y={yo}, r={ro}")

        # 그리기 화면으로 복귀
        click(*retry_pos)
        time.sleep(0.7)

        draw_circle(cx, cy, radius)

        time.sleep(RESULT_WAIT)

        score = read_score()

        if score is None:
            print("점수 인식 실패")
            continue

        print(f"점수: {score}")

        if score > best_score:
            best_score = score
            best_params = (xo, yo, ro, cx, cy, radius)
            print("새 최고점:", best_score, best_params)

        if score >= 99.9:
            print("100점 근접 조합 발견")
            break

    print("====================================")
    print("튜닝 종료")
    print("최고 점수:", best_score)
    print("최고 조합:", best_params)
    print("====================================")

# ================= 메인 =================

print("====================================")
print("F8  : 현재 마우스 위치를 공 중심으로 저장")
print("F9  : 자동 튜닝 시작")
print("ESC : 종료")
print("====================================")

while True:
    if keyboard.is_pressed("f8"):
        while keyboard.is_pressed("f8"):
            time.sleep(0.01)

        base_center = get_cursor_pos()
        print("공 중심 저장:", base_center)

    if keyboard.is_pressed("f9"):
        while keyboard.is_pressed("f9"):
            time.sleep(0.01)

        run_tuner()

    if keyboard.is_pressed("esc"):
        print("종료")
        break