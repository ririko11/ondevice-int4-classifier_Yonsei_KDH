"""[PC] 실제 사진으로 연구실 물건 9종 + '없음' 을 학습하고 TFLite 4종으로 변환

  python prepare_data.py   (사진 내려받기, 처음 한 번)
  python train.py          (학습 + 변환)

ImageNet 으로 사전학습된 MobileNetV2 는 그대로 두고, 마지막 분류층만 새로 학습합니다 (전이학습).
photos/<이름>/ 에 직접 찍은 사진(JPG/PNG)을 넣으면 학습에 함께 쓰이고 더 크게 반영됩니다.
처음에는 20분쯤 걸리고, 계산 결과를 data/features.npz 에 저장해 두므로 다음부터는 몇 분이면 됩니다.
"""
import csv
import glob
import os

import cv2
import numpy as np
import tensorflow as tf

from classifier import HERE, KINDS, LABELS, MODEL_DIR, SIZE, imread, model_path

DATA = os.path.join(HERE, "data")
VIEWS = 4                # 사진 1장을 조금씩 다르게 4번 보여 줌
RARE_VIEWS = 16          # 사진이 적은 물건(치약, 버즈)은 16번
MY_VIEWS = 24          # 직접 찍은 사진은 24번
RGBD_VIEWS = 4           # 배경이 없는 사진은 실제 배경에 4번씩 합성
CACHE = os.path.join(DATA, "features.npz")


def load_list():
    """[(사진 경로, 물건 위치, 이름 번호, train/test, 직접 찍은 사진인지)]"""
    rows = []
    with open(os.path.join(HERE, "data_list.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            path = os.path.join(DATA, r["label"], r["id"] + ".jpg")
            if os.path.exists(path[:-4] + ".txt"):
                with open(path[:-4] + ".txt") as g:
                    rows.append((path, [float(v) for v in g.read().split()], LABELS.index(r["label"]), r["split"], False))
    for i, label in enumerate(LABELS):
        for path in sorted(glob.glob(os.path.join(glob.escape(os.path.join(HERE, "photos", label)), "*"))):
            rows.append((path, [0.1, 0.1, 0.9, 0.9], i, "train", True))
    return rows


def view(img, box, rng=None):
    """물건 주변 정사각형을 잘라 224x224 로. rng 가 있으면 위치, 크기, 각도, 밝기를 조금씩 바꿈"""
    h, w = img.shape[:2]
    side = max((box[2] - box[0]) * w, (box[3] - box[1]) * h)
    cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
    angle, scale = 0.0, 1.3
    if rng is not None:
        scale = rng.uniform(1.0, 2.0)
        cx, cy = cx + rng.uniform(-0.15, 0.15) * side, cy + rng.uniform(-0.15, 0.15) * side
        angle = rng.uniform(-30, 30)
    m = cv2.getRotationMatrix2D((cx, cy), angle, SIZE / (side * scale))
    m[:, 2] += SIZE / 2 - np.array([cx, cy])
    out = cv2.warpAffine(img, m, (SIZE, SIZE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT_101)
    if rng is not None:
        if rng.random() < 0.5:
            out = out[:, ::-1]
        x = out.astype(np.float32) * rng.uniform(0.6, 1.35) * rng.uniform(0.9, 1.1, 3) + rng.uniform(-15, 15)
        if rng.random() < 0.3:                          # 웹캠처럼 살짝 흐리게
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 1.6))
        out = np.clip(x + rng.normal(0, rng.uniform(0, 6), x.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def paste(obj, background, rng):
    """배경이 검게 지워진 물건 사진을 실제 배경 위에 올림"""
    mask = (obj.max(axis=2) > 0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))       # 물건 안의 작은 구멍 메우기
    h, w = obj.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-180, 180), SIZE * rng.uniform(0.5, 0.95) / max(h, w))
    m[:, 2] += SIZE / 2 - np.array([w / 2, h / 2]) + rng.uniform(-20, 20, 2)
    obj = cv2.warpAffine(obj, m, (SIZE, SIZE)).astype(np.float32) * rng.uniform(0.7, 1.3)
    a = cv2.GaussianBlur(cv2.warpAffine(mask, m, (SIZE, SIZE)), (3, 3), 0).astype(np.float32)[..., None] / 255
    out = np.clip(cv2.cvtColor(background, cv2.COLOR_RGB2BGR) * (1 - a) + obj * a + rng.normal(0, 4, obj.shape), 0, 255)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)


def test_set():
    xs, ys = [], []
    for path, box, label, split, _ in load_list():
        if split == "test":
            xs.append(view(imread(path), box))
            ys.append(label)
    return np.array(xs), np.array(ys)


def main():
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)
    feature = tf.keras.Model(base.input, base.layers[-2].output)           # 1000종 분류층 직전의 특징 1280개
    extractor = tf.keras.Model(inputs, feature(tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)))

    def features(images):
        data = tf.data.Dataset.from_generator(lambda: (images[i:i + 64].astype(np.float32) for i in range(0, len(images), 64)),
                                              output_signature=tf.TensorSpec((None, SIZE, SIZE, 3), tf.float32))
        return extractor.predict(data, verbose=0)

    def views(items, count, rng):
        xs, ys = [], []
        for path, box, label, _, _ in items:
            img = imread(path)
            if img is None:
                print(f"  읽을 수 없어 제외: {path} (아이폰 HEIC 는 JPG 로 바꿔 주세요)")
                continue
            for _ in range(count):
                xs.append(view(img, box, rng))
                ys.append(label)
        return np.array(xs), np.array(ys)

    rng = np.random.default_rng(0)
    items = load_list()
    public = [r for r in items if r[3] == "train" and not r[4]]
    mine = [r for r in items if r[4]]
    if not public:
        raise SystemExit("학습 사진이 없습니다. python prepare_data.py 를 먼저 실행하세요.")
    if os.path.exists(CACHE):
        with np.load(CACHE) as z:
            fx, ys, ft, ty, calib = (z[k] for k in ("fx", "ys", "ft", "ty", "calib"))
        print("저장해 둔 공개 사진 특징 사용", flush=True)
    else:
        print(f"공개 사진 {len(public)}장에서 특징 추출 중 (처음 한 번, 20분쯤)", flush=True)
        photos = np.bincount([r[2] for r in public], minlength=len(LABELS))
        xa, ya = views([r for r in public if photos[r[2]] >= 300], VIEWS, rng)
        xb, yb = views([r for r in public if photos[r[2]] < 300], RARE_VIEWS, rng)
        xs, ys = np.concatenate([xa, xb]), np.concatenate([ya, yb])
        del xa, xb
        backgrounds = xs[ys == LABELS.index("none")]
        rx, ry = [], []
        for i, label in enumerate(LABELS):
            for path in sorted(glob.glob(os.path.join(glob.escape(os.path.join(DATA, "rgbd", label)), "*.png"))):
                obj = imread(path)
                for _ in range(RGBD_VIEWS):
                    rx.append(paste(obj, backgrounds[rng.integers(len(backgrounds))], rng))
                    ry.append(i)
        if rx:
            xs, ys = np.concatenate([xs, np.array(rx)]), np.concatenate([ys, np.array(ry)])
        tx, ty = test_set()
        fx, ft = features(xs), features(tx)
        calib = xs[rng.choice(len(xs), 200, replace=False)]
        np.savez(CACHE, fx=fx, ys=ys, ft=ft, ty=ty, calib=calib)
    if mine:
        mx, my = views(mine, MY_VIEWS, rng)
        if len(mx):
            fx, ys = np.concatenate([fx, features(mx)]), np.concatenate([ys, my])
            calib = np.concatenate([calib, mx[rng.choice(len(mx), min(60, len(mx)), replace=False)]])
            print("직접 찍은 사진", {n: sum(r[2] == i for r in mine) for i, n in enumerate(LABELS) if any(r[2] == i for r in mine)})
    print("학습 사진(변형 포함)", {n: int((ys == i).sum()) for i, n in enumerate(LABELS)}, flush=True)

    tf.keras.utils.set_random_seed(0)
    head = tf.keras.Sequential([tf.keras.Input((1280,)), tf.keras.layers.Dropout(0.3),
                                tf.keras.layers.Dense(len(LABELS), activation="softmax",
                                                      kernel_regularizer=tf.keras.regularizers.l2(1e-4))])
    head.compile(tf.keras.optimizers.Adam(1e-3), tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    count = np.bincount(ys, minlength=len(LABELS))
    weight = {i: float(np.sqrt(count.max() / max(c, 1))) for i, c in enumerate(count)}     # 사진이 적은 물건을 더 반영
    order = rng.permutation(len(fx))
    head.fit(fx[order], ys[order], batch_size=128, epochs=20, class_weight=weight, verbose=0)

    pred = head.predict(ft, verbose=0).argmax(1)
    print(f"시험 사진 {len(ty)}장 정확도 {(pred == ty).mean() * 100:.1f}%")
    for i, n in enumerate(LABELS):
        wrong = np.bincount(pred[(ty == i) & (pred != i)], minlength=len(LABELS))
        print(f"  {n:<13}{(pred[ty == i] == i).mean() * 100:6.1f}%  ({(ty == i).sum()}장)"
              + (f"  주로 헷갈린 것: {LABELS[wrong.argmax()]} {wrong.max()}장" if wrong.sum() else ""))

    model = tf.keras.Model(inputs, head(extractor(inputs), training=False))
    calib = calib.astype(np.float32)
    os.makedirs(MODEL_DIR, exist_ok=True)
    for kind in KINDS[:4]:                                  # int4 는 quantize4.py 에서 만듦
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if kind != "fp32":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if kind == "float16":
            conv.target_spec.supported_types = [tf.float16]
        if kind == "int8":
            conv.representative_dataset = lambda: ([c[None]] for c in calib)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        data = conv.convert()
        with open(model_path(kind), "wb") as f:
            f.write(data)
        print(f"mobilenet_{kind}.tflite  {len(data) / 1024 / 1024:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
