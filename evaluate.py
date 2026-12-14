"""[PC] 학습에 쓰지 않은 시험 사진으로 모델 5종의 정확도 비교 -> results/accuracy.csv

PC 에서는 dynamic 모델이 매우 느려 전체가 10분 넘게 걸립니다. 빼고 하려면: python evaluate.py --fast
"""
import csv
import os
import sys

import numpy as np

from classifier import HERE, KINDS, LABELS, Classifier
from train import test_set


def main():
    xs, ys = test_set()
    if not len(xs):
        raise SystemExit("시험 사진이 없습니다. python prepare_data.py 를 먼저 실행하세요.")
    rows = []
    print(f"시험 사진 {len(ys)}장 (물건 {len(LABELS) - 1}종 + 없음)")
    for kind in [k for k in KINDS if k != "dynamic" or "--fast" not in sys.argv]:
        clf = Classifier(kind)
        pred = np.array([clf.run_rgb(x)[0].argmax() for x in xs])
        each = [f"{(pred[ys == i] == i).mean() * 100:.1f}" for i in range(len(LABELS))]
        rows.append([kind, f"{clf.size_mb:.2f}", f"{(pred == ys).mean() * 100:.1f}", len(ys)] + each)
        print(f"{kind:<9}{clf.size_mb:6.2f} MB  정확도 {(pred == ys).mean() * 100:.1f}%", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "accuracy.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["model", "size_mb", "accuracy_pct", "photos"] + LABELS] + rows)


if __name__ == "__main__":
    main()
