"""[PC] data_list.csv 에 적힌 실제 사진을 내려받아 물건 주변만 잘라 data/ 에 저장

이미 받은 사진은 건너뛰므로, 중간에 끊기면 다시 실행하면 됩니다.
치약, 칫솔, 펜, 물병은 여러 각도에서 찍은 RGB-D Object Dataset 사진도 data/rgbd/ 에 받습니다.
"""
import csv
import io
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MAX_SIDE = 400                       # 저장할 사진의 긴 변
commons_lock = threading.Lock()      # 위키미디어는 한 번에 하나씩 천천히 받음


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "generic-client/1.0"})
    for attempt in range(4):
        try:
            if "wikimedia" in url:
                with commons_lock:
                    time.sleep(1.0)
                    return urllib.request.urlopen(req, timeout=40).read()
            return urllib.request.urlopen(req, timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return None
            time.sleep(min(int(e.headers.get("Retry-After") or 5), 60) + attempt * 3)
        except OSError:
            time.sleep(2 + attempt * 3)
    return None


def crop_region(img, box):
    """물건을 가운데 두고 2배 넓이의 주변까지 자름. (자른 사진, 그 안에서의 물건 위치)"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    half, cx, cy = max(x1 - x0, y1 - y0), (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0, X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
    region = img[Y0:Y1, X0:X1]
    rh, rw = region.shape[:2]
    s = min(1.0, MAX_SIDE / max(rh, rw))
    if s < 1:
        region = cv2.resize(region, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return region, [(x0 - X0) / rw, (y0 - Y0) / rh, (x1 - X0) / rw, (y1 - Y0) / rh]


def work(row):
    path = os.path.join(DATA, row["label"], row["id"] + ".jpg")
    box_path = path[:-4] + ".txt"
    if os.path.exists(box_path):
        return True
    raw = fetch(row["url"])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if img is None:
        return False
    region, box = crop_region(img, [float(row[k]) for k in ("x0", "y0", "x1", "y1")])
    if min(region.shape[:2]) < 24:
        return False
    cv2.imencode(".jpg", region, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(path)
    with open(box_path, "w") as f:
        f.write(" ".join(f"{v:.4f}" for v in box))
    return True


RGBD_URL = "https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval/rgbd-dataset_eval.zip"
RGBD = {"toothpaste": "toothpaste", "toothbrush": "toothbrush", "marker": "pen", "water_bottle": "water_bottle"}


class HttpFile(io.RawIOBase):
    """인터넷에 있는 zip 에서 필요한 부분만 받기 위한 파일 흉내 (전체 643MB 를 받지 않음)"""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise OSError("서버가 부분 내려받기를 지원하지 않습니다.")
                    data = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def get_rgbd():
    """물건마다 제품 5개 x 각도 3개 x 8장 = 120장"""
    out = os.path.join(DATA, "rgbd")
    if all(len(os.listdir(os.path.join(out, n))) >= 120 for n in RGBD.values() if os.path.isdir(os.path.join(out, n))) \
            and all(os.path.isdir(os.path.join(out, n)) for n in RGBD.values()):
        return
    print("여러 각도에서 찍은 사진을 받습니다.", flush=True)
    with zipfile.ZipFile(io.BufferedReader(HttpFile(RGBD_URL), 1 << 18)) as z:
        frames = {}
        for info in z.infolist():
            m = re.search(r"/([a-z_]+)_(\d+)/\1_\2_(\d+)_(\d+)_crop\.png$", info.filename)
            if m and m[1] in RGBD:
                frames.setdefault(m[1], {}).setdefault(int(m[2]), {}).setdefault(int(m[3]), []).append((int(m[4]), info))
        for name, products in frames.items():
            os.makedirs(os.path.join(out, RGBD[name]), exist_ok=True)
            for k in sorted(products)[:5]:
                for angle, shots in products[k].items():
                    shots.sort(key=lambda t: t[0])
                    for i in np.linspace(0, len(shots) - 1, 8).astype(int):
                        path = os.path.join(out, RGBD[name], f"{k}_{angle}_{shots[i][0]}.png")
                        if not os.path.exists(path):
                            data = z.read(shots[i][1])
                            with open(path, "wb") as f:
                                f.write(data)


def main():
    with open(os.path.join(HERE, "data_list.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if "--demo" in sys.argv:         # object_cam.py --demo 에서 보여 줄 시험 사진만 (이름마다 4장)
        test, count = [r for r in rows if r["split"] == "test"], {}
        rows = [r for r in test if count.setdefault(r["label"], []).append(1) or len(count[r["label"]]) <= 4]
    for label in {r["label"] for r in rows}:
        os.makedirs(os.path.join(DATA, label), exist_ok=True)
    print(f"실제 사진 {len(rows)}장을 준비합니다.", flush=True)
    ok = 0
    with ThreadPoolExecutor(24) as pool:
        for i, good in enumerate(pool.map(work, rows), 1):
            ok += good
            if i % 500 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} (성공 {ok})", flush=True)
    if ok < len(rows) * 0.9:
        sys.exit("받지 못한 사진이 많습니다. 인터넷 연결을 확인하고 다시 실행하세요.")
    if "--demo" not in sys.argv:
        get_rgbd()


if __name__ == "__main__":
    main()
