"""DVS(이벤트 카메라)처럼 밝기가 바뀐 곳만 보고, 화면이 바뀌었을 때만 AI를 실행하게 함

일반 웹캠 영상으로 흉내 낸 것이며 실제 DVS 센서는 아닙니다.
"""
import cv2
import numpy as np

GRID = 40            # 화면을 40x40 칸으로 줄여서 비교 (카메라 잡음이 평균으로 사라짐)
LEVEL = 0.15         # 로그 밝기가 이만큼 바뀐 칸을 '이벤트' 로 봄 (약 16% 밝기 변화)
AREA = 0.02          # 이벤트가 전체 칸의 2% 를 넘으면 화면이 바뀐 것
SETTLE = 10          # 바뀐 뒤에는 답이 확정되도록 이만큼 더 실행


class EventGate:
    def __init__(self):
        self.base, self.left = None, 0
        self.events = np.zeros((GRID, GRID), np.int8)

    def reset(self):
        self.base = None

    def changed(self, bgr):
        """이번 영상에서 AI를 실행해야 하면 True"""
        h, w = bgr.shape[:2]
        s = min(h, w)
        crop = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        gray = cv2.cvtColor(cv2.resize(crop, (GRID, GRID), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        now = np.log(gray.astype(np.float32) + 10)            # 10: 어두운 곳의 잡음이 커지지 않게
        if self.base is None:
            self.base, self.left = now, SETTLE
            self.events[:] = 0
        else:
            diff = now - self.base                            # 마지막으로 AI가 본 화면과 비교 -> 천천히 바뀌어도 놓치지 않음
            self.events = (diff > LEVEL).astype(np.int8) - (diff < -LEVEL).astype(np.int8)
            if np.count_nonzero(self.events) > AREA * GRID * GRID:
                self.base, self.left = now, SETTLE
        if self.left > 0:
            self.left -= 1
            return True
        return False
