import math
import time
import ctypes
import keyboard
import cv2
import numpy as np
from PIL import ImageGrab
from ctypes import wintypes

# ===== 설정 =====
TEMPLATE_FILE = "ball_template.png"

DURATION = 4.5
STEPS = 1440

# 템플릿 기준 원 보정값
CENTER_X_OFFSET = 0
CENTER_Y_OFFSET = 0
RADIUS_OFFSET = -2

MATCH_THRESHOLD = 0.55

# ===== Windows API =====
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

def get_screen_size():
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

def send_mouse(flags, x=None, y=None):
    sw, sh = get_screen_size()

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

def find_ball():
    template = cv2.imread(TEMPLATE_FILE, cv2.IMREAD_COLOR)

    if template is None:
        raise FileNotFoundError(f"{TEMPLATE_FILE} 파일을 찾을 수 없습니다.")

    screenshot = ImageGrab.grab()
    screen = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)

    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    if max_val < MATCH_THRESHOLD:
        print(f"템플릿 매칭 실패: 유사도 {max_val:.3f}")
        return None

    x, y = max_loc
    h, w = template.shape[:2]

    cx = x + w // 2 + CENTER_X_OFFSET
    cy = y + h // 2 + CENTER_Y_OFFSET
    radius = min(w, h) // 2 + RADIUS_OFFSET

    print(f"축구공 인식 완료: 유사도={max_val:.3f}, 중심=({cx}, {cy}), 반지름={radius}")

    return cx, cy, radius

def draw_circle(cx, cy, radius):
    start_x = cx
    start_y = cy - radius

    move_to(start_x, start_y)
    time.sleep(0.05)

    mouse_down()

    start_time = time.perf_counter()

    for i in range(STEPS + 1):
        angle = math.radians((i * 360 / STEPS) - 90)

        x = round(cx + math.cos(angle) * radius)
        y = round(cy + math.sin(angle) * radius)

        move_to(x, y)

        target = start_time + ((i + 1) * DURATION / STEPS)
        while time.perf_counter() < target:
            pass

    mouse_up()

def main():
    print("====================================")
    print("P : 축구공 인식 후 원 그리기")
    print("ESC : 종료")
    print("====================================")

    while True:
        if keyboard.is_pressed("p"):
            while keyboard.is_pressed("p"):
                time.sleep(0.01)

            result = find_ball()

            if result:
                cx, cy, radius = result
                draw_circle(cx, cy, radius)
                print("원 그리기 완료")

        if keyboard.is_pressed("esc"):
            print("프로그램 종료")
            break

try:
    main()

except Exception as e:
    print("오류 발생:")
    print(e)
    input("Enter를 누르면 종료합니다...")