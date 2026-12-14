"""웹캠 영상을 실시간으로 분류해 물건 이름을 화면에 표시 (PC / 라즈베리파이 공용)

  python object_cam.py                 웹캠 실행 (카메라 번호 자동)
  python object_cam.py --fullscreen    전체 화면 (라즈베리파이 터치스크린)
  python object_cam.py --demo          웹캠 대신 학습에 쓰지 않은 실제 사진으로 실행 (PC 검증용)
  python object_cam.py --bench         모델 5종의 크기, 속도, 메모리 측정

오른쪽 터치 또는 m : 모델 바꾸기
왼쪽 영상 터치 또는 g : 화면이 바뀔 때만 AI 실행 켜기/끄기
s : 화면 저장,  q : 종료 (터치는 오른쪽 아래 QUIT)
"""
import argparse
import csv
import os
import platform
import subprocess
import sys
import time

from event_gate import EventGate
from classifier import BACKEND, HERE, KINDS, LABELS, NONE, Classifier, imread, memory_mb
import cv2
import numpy as np

W, H, SIDE = 800, 480, 480
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, GREEN = (245, 245, 245), (150, 150, 150), (90, 200, 80)
LIVE_KINDS = ["fp32", "int8", "int4"]       # dynamic 은 PC에서 매우 느려 --bench 로만 비교
QUIT = (690, 436, 100, 36)
SURE = 0.60                                    # 확률이 이보다 높고
HOLD = 4                                       # 이만큼 연속으로 같은 답이면 확정하고 알림음 재생
RESULT_DIR = os.path.join(HERE, "results")


def ding():
    """기다리지 않고 소리만 냄. 스피커가 없어도 화면 동작에는 영향 없음"""
    path = os.path.join(HERE, "assets", "ding.wav")
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            subprocess.Popen(["aplay", "-q", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, RuntimeError):
        pass


class App:
    def __init__(self, kind="int8", sound=ding, gate=True, models=None):
        self.models = models or {}
        self.gate_on, self.gate, self.runs, self.frames, self.running, self.ms = gate, EventGate(), 0, 0, False, 0.0
        self.sound = sound
        self.names = {n: imread(os.path.join(HERE, "assets", f"{n}.png")) for n in LABELS}    # 큰 한글 이름 그림
        self.flash_until, self.fps, self.last, self.quit = 0.0, 0.0, None, False
        self.set_model(kind)

    def set_model(self, kind):
        if kind not in self.models:
            self.models[kind] = Classifier(kind)
        self.clf = self.models[kind]
        self.prob, self.same, self.candidate, self.shown = None, 0, None, None
        self.gate.reset()

    def next_model(self):
        self.set_model(LIVE_KINDS[(LIVE_KINDS.index(self.clf.kind) + 1) % len(LIVE_KINDS)])

    def click(self, x, y):
        qx, qy, qw, qh = QUIT
        if qx <= x < qx + qw and qy <= y < qy + qh:
            self.quit = True
        elif x < SIDE:
            self.switch_gate()
        else:
            self.next_model()

    def switch_gate(self):
        self.gate_on, self.runs, self.frames = not self.gate_on, 0, 0
        self.gate.reset()

    def step(self, frame):
        changed = self.gate.changed(frame)
        self.running = changed or not self.gate_on                                 # 화면이 그대로면 AI를 쉬게 함
        self.frames += 1
        if self.running:
            self.runs += 1
            self.classify(frame)
        now = time.time()
        if self.last is not None:
            fps = 1 / max(now - self.last, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * fps if self.fps else fps
        self.last = now
        return self.draw(frame)

    def classify(self, frame):
        p, self.ms = self.clf.run_frame(frame)
        self.prob = p if self.prob is None else 0.5 * self.prob + 0.5 * p          # 깜빡임 방지
        best = LABELS[int(self.prob.argmax())]
        now_is = best if self.prob.max() >= SURE else NONE
        self.same = self.same + 1 if now_is == self.candidate else 1
        self.candidate = now_is
        if self.same >= HOLD and now_is != self.shown:
            self.shown = now_is
            if now_is != NONE:                                                     # 새 물건을 알아본 순간
                self.sound()
                self.flash_until = time.time() + 0.4

    def draw(self, frame):
        def text(s, x, y, scale, color=WHITE, thick=1):
            cv2.putText(c, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)

        c = np.full((H, W, 3), 28, np.uint8)
        h, w = frame.shape[:2]
        s = min(h, w)
        c[:, :SIDE] = cv2.resize(frame[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s], (SIDE, SIDE))
        found = self.shown not in (None, NONE)
        if found:
            flash = time.time() < self.flash_until
            cv2.rectangle(c, (0, 0), (SIDE - 1, H - 1), GREEN, 24 if flash else 8)
            cv2.rectangle(c, (0, 370), (SIDE, H), (255, 255, 255) if flash else (25, 25, 25), -1)
            mask = self.names.get(self.shown)
            if mask is not None:
                mh, mw = mask.shape[:2]
                x, y = (SIDE - mw) // 2, 370 + (110 - mh) // 2
                a = mask.astype(np.float32) / 255
                roi = c[y:y + mh, x:x + mw]
                roi[:] = (roi * (1 - a) + np.array(GREEN) * a).astype(np.uint8)
            else:
                text(self.shown, 30, 440, 1.8, GREEN, 4)

        x = SIDE + 18
        text(f"{self.clf.kind}  {self.clf.size_mb:.1f} MB", x, 36, 0.8, WHITE, 2)
        text(f"{self.ms:.1f} ms   {self.fps:.0f} FPS", x, 66, 0.6, GRAY)
        for i, k in enumerate(np.argsort(self.prob)[::-1][:3]):
            y = 104 + i * 52
            color = GREEN if LABELS[k] == self.shown and found else WHITE
            text(LABELS[k], x, y, 0.6, color)
            text(f"{self.prob[k] * 100:.0f}%", W - 60, y, 0.6, color)
            cv2.rectangle(c, (x, y + 8), (W - 14, y + 20), (60, 60, 60), -1)
            cv2.rectangle(c, (x, y + 8), (x + int((W - 14 - x) * float(self.prob[k])), y + 20), color, -1)
        view = np.full((*self.gate.events.shape, 3), 45, np.uint8)                  # 이벤트 화면: 밝아진 곳 빨강, 어두워진 곳 파랑
        view[self.gate.events > 0], view[self.gate.events < 0] = (60, 60, 240), (240, 140, 60)
        c[262:422, x:x + 160] = cv2.resize(view, (160, 160), interpolation=cv2.INTER_NEAREST)
        text("AI RUN" if self.running else "AI REST", x + 172, 290, 0.65, GREEN if self.running else GRAY, 2)
        text("AI used", x + 172, 330, 0.5, GRAY)
        text(f"{self.runs / max(self.frames, 1) * 100:.0f}%", x + 172, 362, 0.9, WHITE, 2)
        text("event gate", x + 172, 396, 0.5, GRAY)
        text("ON" if self.gate_on else "OFF", x + 172, 418, 0.55, GREEN if self.gate_on else GRAY, 2)
        text("tap: model / video: gate", x, 450, 0.4, GRAY)
        qx, qy, qw, qh = QUIT
        cv2.rectangle(c, (qx, qy), (qx + qw, qy + qh), (70, 64, 60), -1)
        text("QUIT", qx + 26, qy + 24, 0.6)
        return c


def open_camera(number):
    """실제로 영상이 나오는 카메라를 찾음. 번호가 -1 이면 0~9번을 차례로 시도"""
    api = {"Windows": cv2.CAP_DSHOW, "Linux": cv2.CAP_V4L2}.get(platform.system(), cv2.CAP_ANY)
    for n in (range(10) if number < 0 else [number]):
        if platform.system() == "Linux" and not os.path.exists(f"/dev/video{n}"):
            continue
        cap = cv2.VideoCapture(n, api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None:
                    print(f"카메라 {n}번 사용 ({frame.shape[1]}x{frame.shape[0]})")
                    return cap
        cap.release()
    return None


class PhotoCamera:
    """학습에 쓰지 않은 시험 사진을 2.5초마다 하나씩 보여 줌"""

    def __init__(self):
        with open(os.path.join(HERE, "data_list.csv"), encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
        groups = [[r for r in rows if r["label"] == n] for n in LABELS]
        self.paths = [os.path.join(HERE, "data", r["label"], r["id"] + ".jpg") for g in zip(*(g[:4] for g in groups)) for r in g]
        self.paths = [p for p in self.paths if os.path.exists(p)]
        if not self.paths:
            raise SystemExit("보여 줄 사진이 없습니다. python prepare_data.py --demo 를 먼저 실행하세요.")
        self.start, self.index = time.time(), -1

    def read(self):
        time.sleep(0.03)
        i = int((time.time() - self.start) / 2.5) % len(self.paths)
        if i != self.index:
            img = imread(self.paths[i])
            with open(self.paths[i][:-4] + ".txt") as f:
                x0, y0, x1, y1 = (float(v) for v in f.read().split())
            h, w = img.shape[:2]                                   # 물건이 화면에 크게 보이도록 (evaluate.py 와 같은 크기)
            side = 1.3 * max((x1 - x0) * w, (y1 - y0) * h)
            m = np.float32([[1, 0, side / 2 - (x0 + x1) / 2 * w], [0, 1, side / 2 - (y0 + y1) / 2 * h]]) * (SIDE / side)
            self.index, self.img = i, cv2.warpAffine(img, m, (SIDE, SIDE), borderMode=cv2.BORDER_REFLECT_101)
        return self.img


def show(app, read, fullscreen, seconds):
    """창을 띄우고 종료할 때까지 반복. 카메라가 끊기면 False"""
    win = "object_cam"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, W, H)
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(win, lambda e, x, y, flags, p: app.click(x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
    start, misses = time.time(), 0
    while not app.quit:
        frame = read()
        if frame is None:
            misses += 1
            if misses >= 30:
                return False
            time.sleep(0.05)
            continue
        misses = 0
        canvas = app.step(frame)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m"):
            app.next_model()
        if key == ord("g"):
            app.switch_gate()
        if key == ord("s"):
            os.makedirs(RESULT_DIR, exist_ok=True)
            cv2.imencode(".png", canvas)[1].tofile(os.path.join(RESULT_DIR, f"screen_{app.clf.kind}_{int(time.time())}.png"))
        if seconds and time.time() - start > seconds:
            break
    cv2.destroyAllWindows()
    return True


def model_memory(kind):
    """모델을 올리고 한 번 추론했을 때 늘어나는 메모리(MB). 서로 섞이지 않게 모델마다 새 프로그램에서 잼 (5번 중앙값)"""
    cmd = [sys.executable, os.path.abspath(__file__), "--memory", kind]
    return float(np.median([float(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()[-1]) for _ in range(5)]))


def print_memory(kind):
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    before = memory_mb()
    clf = Classifier(kind)
    clf.run_frame(img)
    print(f"{memory_mb() - before:.2f}")


def bench():
    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)     # 속도는 사진 내용과 무관
    device, rows = f"{platform.system()} {platform.machine()}", []
    print(f"\n장치: {device} / {BACKEND}\n{'model':<10}{'MB':>7}{'ms(4 threads)':>15}{'ms(1 thread)':>14}{'memory MB':>11}")
    for kind in KINDS:
        ms = []
        for threads in (4, 1):
            clf, times, start = Classifier(kind, threads), [], time.time()
            for _ in range(3):
                clf.run_frame(img)
            while len(times) < 100 and (len(times) < 5 or time.time() - start < 8):
                times.append(clf.run_frame(img)[1])
            ms.append(float(np.median(times)))
        mem = model_memory(kind)
        rows.append([device, kind, f"{clf.size_mb:.2f}", f"{ms[0]:.2f}", f"{ms[1]:.2f}", f"{mem:.1f}", time.strftime("%Y-%m-%d %H:%M")])
        print(f"{kind:<10}{clf.size_mb:>7.2f}{ms[0]:>15.2f}{ms[1]:>14.2f}{mem:>11.1f}", flush=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, f"speed_{platform.system()}_{platform.machine()}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["device", "model", "size_mb", "median_ms_4threads", "median_ms_1thread", "memory_mb", "measured_at"]] + rows)
    print(f"저장: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=-1, help="카메라 번호 (기본: 자동)")
    ap.add_argument("--model", choices=LIVE_KINDS, default="int8")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--memory", choices=KINDS, help=argparse.SUPPRESS)      # --bench 가 내부에서 사용
    ap.add_argument("--seconds", type=float, default=0, help="이 시간이 지나면 자동 종료 (점검용)")
    args = ap.parse_args()
    if args.memory:
        return print_memory(args.memory)
    if args.bench:
        return bench()
    if args.demo:
        show(App(args.model), PhotoCamera().read, args.fullscreen, args.seconds)
        return
    cap = open_camera(args.camera)
    if cap is None:
        print("카메라를 찾지 못했습니다. USB 연결을 확인하거나 --camera 번호를 지정하세요.")
        sys.exit(2)
    ok = show(App(args.model), lambda: cap.read()[1], args.fullscreen, args.seconds)
    cap.release()
    if not ok:
        print("카메라 영상이 끊겼습니다. USB 연결을 확인하고 다시 실행하세요.")
        sys.exit(3)


if __name__ == "__main__":
    main()
