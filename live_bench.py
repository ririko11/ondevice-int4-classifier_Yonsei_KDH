"""같은 영상으로 '매번 실행' 과 '화면이 바뀔 때만 실행' 을 비교 -> results/live_<장치>.csv

  python live_bench.py              웹캠으로 30초 녹화한 뒤 조건마다 그대로 다시 재생하며 측정
  python live_bench.py --demo       웹캠 없이 시험 사진으로 만든 영상 사용 (PC 동작 확인용)

녹화 영상은 메모리에만 두고 저장하지 않습니다.
라즈베리파이 5에서는 보드의 전원 칩(PMIC)이 알려 주는 전력도 함께 잽니다 (USB 장치 등은 빠진 값).
"""
import argparse
import csv
import os
import platform
import re
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from classifier import LABELS, NONE
from object_cam import RESULT_DIR, App, PhotoCamera, open_camera


def board_watts():
    """전원 칩이 재는 전압 x 전류의 합(W). 라즈베리파이 5가 아니면 None"""
    try:
        text = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    amp = dict(re.findall(r"(\S+)_A\s+current\(\d+\)=([\d.]+)A", text))
    volt = dict(re.findall(r"(\S+)_V\s+volt\(\d+\)=([\d.]+)V", text))
    rails = [float(amp[k]) * float(volt[k]) for k in amp if k in volt]
    return sum(rails) if rails else None


class Power(threading.Thread):
    """0.5초마다 전력을 재서 평균을 냄"""

    def __init__(self):
        super().__init__(daemon=True)
        self.values, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            w = board_watts()
            if w is None:
                return
            self.values.append(w)
            self.stop.wait(0.5)

    def finish(self):
        self.stop.set()
        self.join()
        return float(np.mean(self.values)) if self.values else None


def record_webcam(number, seconds):
    cap = open_camera(number)
    if cap is None:
        raise SystemExit("카메라를 찾지 못했습니다. USB 연결을 확인하세요.")
    print(f"\n{seconds}초 동안 녹화합니다. 물건 2~3개를 하나씩 보여 주고, 사이에는 잠깐 비워 두세요.", flush=True)
    for i in (3, 2, 1):
        print(i, flush=True)
        end = time.time() + 1
        while time.time() < end:
            cap.read()
    print("녹화 시작", flush=True)
    start, frames = time.time(), []
    while time.time() - start < seconds:
        ok, frame = cap.read()
        if ok:
            frames.append((time.time() - start, cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))
    cap.release()
    print(f"녹화 끝 ({len(frames)}장)", flush=True)
    return frames


def record_demo(seconds):
    """사진 5초 -> 빈 화면 5초를 반복하고, 손떨림과 카메라 잡음을 섞은 영상"""
    cam, rng, frames = PhotoCamera(), np.random.default_rng(0), []
    blank = np.full((480, 640, 3), 120, np.uint8)
    for i in range(int(seconds * 30)):
        n, t = divmod(i / 30, 10)
        img = blank.copy()
        if t < 5:
            cam.start, cam.index = time.time() - 2.5 * (int(n) % len(cam.paths)) - 0.1, -1
            if t < 0.04:
                photo = cam.read()
            dx, dy = (rng.normal(0, 1, 2)).round().astype(int)
            img[:, 80:560] = np.roll(photo, (dy, dx), (0, 1))
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        frames.append((i / 30, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))
    return frames


def play(frames, kind, gate):
    """녹화한 영상을 실제 속도로 다시 보여 주며 측정"""
    found = []
    app = App(kind, gate=gate, sound=lambda: found.append(app.shown))
    app.step(cv2.imdecode(frames[0][1], cv2.IMREAD_COLOR))
    app = App(kind, gate=gate, sound=lambda: found.append(app.shown), models=app.models)
    found.clear()
    power = Power()
    power.start()
    start, cpu, shown = time.time(), time.process_time(), 0
    for t, jpg in frames:
        wait = start + t - time.time()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.1:
            continue                                   # 늦으면 실제 카메라처럼 건너뜀
        app.step(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
        shown += 1
    seconds, cpu = time.time() - start, time.process_time() - cpu
    return {"model": kind, "gate": int(gate), "frames": shown, "ai_runs": app.runs, "cpu_pct": cpu / seconds * 100,
            "watts": power.finish(), "found": " ".join(found)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=-1)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", default="int4")
    args = ap.parse_args()
    frames = record_demo(args.seconds) if args.demo else record_webcam(args.camera, args.seconds)
    if len(frames) < 30:
        sys.exit("영상이 거의 들어오지 않았습니다. 카메라를 확인하세요.")
    power = Power()
    power.start()
    time.sleep(10 if board_watts() else 0.1)
    idle = power.finish()
    fmt = lambda v, d=2: "" if v is None else f"{v:.{d}f}"
    if idle:
        print(f"쉴 때 전력 {idle:.2f} W")
    print(f"\n{'model':<9}{'mode':<14}{'frames':>7}{'AI runs':>9}{'CPU %':>8}{'W':>7}  found")
    device, rows = f"{platform.system()} {platform.machine()}", []
    for kind, gate in (("fp32", False), (args.model, False), (args.model, True)):
        r = play(frames, kind, gate)
        print(f"{kind:<9}{'on change' if gate else 'every frame':<14}{r['frames']:>7}{r['ai_runs']:>9}{r['cpu_pct']:>8.0f}{fmt(r['watts']):>7}  {r['found']}", flush=True)
        rows.append([device, "demo" if args.demo else "webcam", kind, r["gate"], r["frames"], r["ai_runs"], fmt(r["cpu_pct"], 1),
                     fmt(r["watts"], 3), fmt(idle, 3), r["found"], time.strftime("%Y-%m-%d %H:%M")])
    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, f"live_{platform.system()}_{platform.machine()}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["device", "video", "model", "gate", "frames", "ai_runs", "cpu_pct", "watts", "idle_watts", "found", "measured_at"]] + rows)
    print("CPU %: 코어 1개를 다 쓰면 100 (라즈베리파이 5는 최대 400)")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
