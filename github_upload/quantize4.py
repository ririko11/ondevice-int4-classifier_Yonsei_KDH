"""[PC] 4비트 양자화 세 가지를 비교하고 가장 좋은 것을 models/mobilenet_int4.tflite.gz 로 저장

  naive : 가중치를 4비트로 그냥 반올림
  fix   : 눈금을 오차가 최소가 되게 고르고, 층마다 출력의 평균과 크기를 원본에 맞춤 (bias correction)
  gptq  : fix + GPTQ. 가중치 하나를 반올림할 때 생긴 오차를 아직 반올림하지 않은 가중치가 나눠 메움

GPTQ: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023
Bias correction: Nagel et al., "Data-Free Quantization Through Weight Equalization and Bias Correction", ICCV 2019

전체 가중치의 약 97% 인 1x1 합성곱만 4비트이고, 개수가 적고 예민한 첫 층, depthwise 층, 분류층은 8비트입니다.
학습은 다시 하지 않고 학습용 사진 128장만 봅니다. 시험 사진은 마지막 채점에만 씁니다. 15분쯤 걸립니다.
비트 수별 비교는 python quantize4.py --sweep (30분쯤)
저장할 때만 4비트로 작아지고, 실행할 때는 8비트 칸에 풀려 TFLite int8 연산으로 계산됩니다(활성값 8비트).
"""
import csv
import gzip
import os
import sys
import time

import numpy as np
import tensorflow as tf

from classifier import HERE, LABELS, SIZE, imread, model_path
from train import CACHE, load_list, test_set, view

K = tf.keras.layers
PHOTOS, BITS = 128, 4


def scaled(x):
    return x.astype(np.float32) / 127.5 - 1


def build():
    """배포 중인 fp32 모델과 같은 Keras 모델 (분류층은 fp32 tflite 에서 가져옴)"""
    with open(model_path("fp32"), "rb") as f:
        it = tf.lite.Interpreter(model_content=f.read(), experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    op = [o for o in it._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"][0]
    base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)
    head = K.Dense(len(LABELS), activation="softmax")
    model = tf.keras.Model(base.input, head(base.layers[-2].output))
    head.set_weights([it.get_tensor(op["inputs"][1]).T, it.get_tensor(op["inputs"][2])])
    return model


def weight_layers(model):
    return [l for l in model.layers if isinstance(l, (K.Conv2D, K.DepthwiseConv2D, K.Dense))]


def is_pointwise(l):
    return isinstance(l, K.Conv2D) and l.kernel_size == (1, 1)


def get_w(l):
    """가중치를 (출력 채널, 나머지) 모양으로"""
    k = l.get_weights()[0]
    if isinstance(l, K.DepthwiseConv2D):
        k = k.transpose(2, 0, 1, 3)
    elif k.ndim == 4:
        k = k.transpose(3, 0, 1, 2)
    else:
        k = k.T
    return k.reshape(len(k), -1), k.shape


def set_w(l, w, shape):
    k = w.reshape(shape).astype(np.float32)
    if isinstance(l, K.DepthwiseConv2D):
        k = k.transpose(1, 2, 0, 3)
    elif k.ndim == 4:
        k = k.transpose(1, 2, 3, 0)
    else:
        k = k.T
    l.set_weights([k] + l.get_weights()[1:])


def snap(w, step, bits):
    top = 2 ** (bits - 1) - 1                                # 4비트면 -7 ~ 7
    return np.clip(np.round(w / step), -top, top) * step


def step_max(w, bits):
    return np.maximum(np.abs(w).max(1, keepdims=True), 1e-12) / (2 ** (bits - 1) - 1)


def step_best(w, bits):
    """출력 채널마다 반올림 오차가 가장 작은 눈금 간격"""
    tries = step_max(w, bits)[None] * np.linspace(0.4, 1.0, 31)[:, None, None]
    error = np.stack([((snap(w, s, bits) - w) ** 2).sum(1) for s in tries])
    return tries[error.argmin(0), np.arange(len(w))]


def gptq(w, h, bits):
    """w: (출력, 입력), h: 입력끼리의 상관 행렬 X^T X / n"""
    w, h, n = w.astype(np.float64).copy(), h.copy(), len(h)
    step, dead = step_best(w, bits), np.diag(h) <= 0         # dead: 한 번도 켜지지 않은 입력
    h[dead, dead], w[:, dead] = 1, 0
    order = np.argsort(-np.diag(h))                          # 영향이 큰 가중치부터
    w, h = w[:, order], h[np.ix_(order, order)]
    h[np.arange(n), np.arange(n)] += 0.01 * np.mean(np.diag(h))
    u = np.linalg.cholesky(np.linalg.inv(h)).T
    for i in range(n):
        q = snap(w[:, i:i + 1], step, bits)
        w[:, i + 1:] -= (w[:, i:i + 1] - q) / u[i, i] @ u[i:i + 1, i + 1:]          # 오차를 남은 가중치로 보정
        w[:, i:i + 1] = q
    return w[:, np.argsort(order)]


def correlation(model, l, x, rng):
    sub, h, count = tf.keras.Model(model.input, l.input), 0, 0
    for i in range(0, len(x), 64):
        v = sub(x[i:i + 64], training=False).numpy().reshape(-1, l.input_shape[-1])
        if len(v) > 40000:
            v = v[rng.choice(len(v), 40000, replace=False)]
        h, count = h + (v.T @ v).astype(np.float64), count + len(v)
    return h / count


def mean_std(model, l, x):
    sub, a, b, count = tf.keras.Model(model.input, l.output), 0, 0, 0
    for i in range(0, len(x), 64):
        v = sub(x[i:i + 64], training=False).numpy().reshape(-1, l.output_shape[-1]).astype(np.float64)
        a, b, count = a + v.sum(0), b + (v ** 2).sum(0), count + len(v)
    return a / count, np.sqrt(np.maximum(b / count - (a / count) ** 2, 1e-12))


def quantize(method, x, original, bits=BITS):
    """original: 층 이름 -> 원본 출력의 (평균, 표준편차). 비어 있으면 채워 넣음"""
    model, fp, rng = build(), None if original else build(), np.random.default_rng(0)
    for i, l in enumerate(weight_layers(model)):
        w, shape = get_w(l)
        if not is_pointwise(l):
            w = snap(w, step_max(w, 8), 8)
        elif method == "naive":
            w = snap(w, step_max(w, bits), bits)
        elif method == "fix":
            w = snap(w, step_best(w, bits), bits)
        else:
            w = gptq(w, correlation(model, l, x, rng), bits)
        set_w(l, w, shape)
        after = [n.outbound_layer for n in l.outbound_nodes if isinstance(n.outbound_layer, K.BatchNormalization)]
        if method != "naive" and after:
            if fp is not None:
                original[i] = mean_std(fp, weight_layers(fp)[i], x)
            (m0, s0), (m1, s1) = original[i], mean_std(model, l, x)
            gamma, beta, mean, var = after[0].get_weights()
            r = np.clip(np.where(s0 > 1e-5, s1 / s0, 1.0), 0.5, 2)
            after[0].set_weights([gamma, beta, m1 - (m0 - mean) * r, var * r ** 2])
    return model


def to_tflite(model):
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    full = tf.keras.Model(inputs, model(K.Rescaling(1 / 127.5, offset=-1)(inputs), training=False))
    with np.load(CACHE) as z:
        calib = z["calib"].astype(np.float32)
    conv = tf.lite.TFLiteConverter.from_keras_model(full)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([c[None]] for c in calib)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert()


def score(data, xs, ys):
    it = tf.lite.Interpreter(model_content=data, num_threads=4)
    it.allocate_tensors()
    i, o, pred = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"], []
    for x in xs:
        it.set_tensor(i, x.astype(np.float32)[None])
        it.invoke()
        pred.append(it.get_tensor(o)[0].argmax())
    pred = np.array(pred)
    return [f"{(pred == ys).mean() * 100:.1f}", len(ys)] + [f"{(pred[ys == k] == k).mean() * 100:.1f}" for k in range(len(LABELS))]


def sweep(x, xs, ys):
    """비트 수를 바꿔 가며 '그냥 반올림' 과 'GPTQ' 의 정확도를 비교 -> results/bit_sweep.csv"""
    out, original = [], {}
    for method, bits in [("naive", b) for b in (8, 6, 5, 4, 3)] + [("gptq", b) for b in (5, 4, 3)]:
        data = to_tflite(quantize(method, x, original if method != "naive" else {0: 0}, bits))
        out.append([method, bits, f"{len(gzip.compress(data, 9, mtime=0)) / 1024 / 1024:.2f}"] + score(data, xs, ys)[:2])
        print(out[-1], flush=True)
        with open(os.path.join(HERE, "results", "bit_sweep.csv"), "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["method", "bits", "size_mb", "accuracy_pct", "photos"]] + out)


def main():
    rng = np.random.default_rng(1)
    rows = [r for r in load_list() if r[3] == "train" and not r[4]]
    photos = [(imread(rows[i][0]), rows[i][1]) for i in rng.permutation(len(rows))[:PHOTOS]]
    x = scaled(np.array([view(img, box, rng) for img, box in photos if img is not None]))
    xs, ys = test_set()
    if "--sweep" in sys.argv:
        return sweep(x, xs, ys)
    out, original = [], {}
    for method in ("naive", "fix", "gptq"):
        start = time.time()
        data = to_tflite(quantize(method, x, original if method != "naive" else {0: 0}))
        packed = gzip.compress(data, 9, mtime=0)
        out.append([method, f"{len(packed) / 1024 / 1024:.2f}"] + score(data, xs, ys))
        print(f"4비트 {method:<6} {out[-1][1]} MB  정확도 {out[-1][2]}%  ({time.time() - start:.0f}초)", flush=True)
    with open(model_path("int4"), "wb") as f:                # 마지막(gptq) 모델
        f.write(packed)
    with open(os.path.join(HERE, "results", "int4_methods.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["model", "size_mb", "accuracy_pct", "photos"] + LABELS] + out)


if __name__ == "__main__":
    main()
