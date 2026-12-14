"""results/ 의 측정값(CSV)을 slides.html 에 넣음. 측정하지 않은 칸은 '측정 전' 으로 표시됨"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def table(name, key=lambda r: r["model"]):
    path = os.path.join(HERE, "results", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {key(r): r for r in csv.DictReader(f)}


def main():
    data = {"accuracy": table("accuracy.csv"), "pc": table("speed_Windows_AMD64.csv"), "pi": table("speed_Linux_aarch64.csv"),
            "int4": table("int4_methods.csv"), "bits": table("bit_sweep.csv", lambda r: r["method"] + r["bits"])}
    path = os.path.join(HERE, "slides.html")
    with open(path, encoding="utf-8") as f:
        html = f.read()
    line = "const R = " + json.dumps(data, ensure_ascii=False) + ";"
    html, n = re.subn(r"^const R = .*;$", lambda m: line, html, flags=re.M)
    if n != 1:
        raise SystemExit("slides.html 에서 'const R = ...;' 줄을 찾지 못했습니다.")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("발표자료에 넣은 측정값:", {k: "있음" if v else "측정 전" for k, v in data.items()})


if __name__ == "__main__":
    main()
