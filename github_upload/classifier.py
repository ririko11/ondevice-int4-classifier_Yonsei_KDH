"""공통 기능: 이름 목록, 사진 읽기, TFLite 분류 (PC / 라즈베리파이 공용)"""
import gzip
import os
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")       # 없는 카메라 번호를 찾을 때 나오는 경고 숨김
import cv2
import numpy as np

# 라즈베리파이: tflite_runtime / PC(Windows): tensorflow 안의 같은 2.14 엔진
try:
    from tflite_runtime.interpreter import Interpreter
    BACKEND = "tflite_runtime"
except ImportError:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
    BACKEND = "tensorflow.lite"

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
KINDS = ["fp32", "dynamic", "float16", "int8", "int4"]
LABELS = ["toothpaste", "toothbrush", "water_bottle", "buds", "mouse", "keyboard", "pen", "smartphone", "headset", "none"]
NONE = "none"
SIZE = 224


def imread(path):
    """한글 경로에서도 읽히는 imread (실패하면 None)"""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def model_path(kind):
    return os.path.join(MODEL_DIR, f"mobilenet_{kind}.tflite" + (".gz" if kind == "int4" else ""))     # int4 는 4비트 값을 압축해 저장


def memory_mb():
    """지금 이 프로그램이 쓰는 메모리(MB)"""
    if os.path.exists("/proc/self/statm"):                  # 라즈베리파이(리눅스)
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 / 1024
    import ctypes                                           # Windows
    info = (ctypes.c_size_t * 10)()                         # [0]=구조체 크기와 페이지 폴트 수, [2]=사용 중인 메모리
    ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32))[0] = 72
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), info, 72):
        raise OSError("메모리 사용량을 읽지 못했습니다.")
    return info[2] / 1024 / 1024


class Classifier:
    def __init__(self, kind, threads=4):
        if not os.path.exists(model_path(kind)):
            raise SystemExit(f"모델 파일이 없습니다: {model_path(kind)}")
        with open(model_path(kind), "rb") as f:           # 한글 경로에서도 열리도록 내용을 직접 읽어 전달
            data = f.read()
        self.kind, self.size_mb = kind, len(data) / 1024 / 1024        # 저장된 파일 크기
        if kind == "int4":
            data = gzip.decompress(data)
        self.it = Interpreter(model_content=data, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]

    def run_rgb(self, rgb):
        """224x224 RGB 사진 -> (이름별 확률, 추론 시간 ms). 정규화는 모델 안에 들어 있음"""
        x = rgb.astype(np.float32)[None]
        t0 = time.perf_counter()
        self.it.set_tensor(self.inp, x)
        self.it.invoke()
        p = self.it.get_tensor(self.out)[0]
        return p, (time.perf_counter() - t0) * 1000

    def run_frame(self, bgr):
        """카메라 영상의 가운데 정사각형을 분류"""
        h, w = bgr.shape[:2]
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        crop = cv2.resize(bgr[y:y + s, x:x + s], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        return self.run_rgb(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
