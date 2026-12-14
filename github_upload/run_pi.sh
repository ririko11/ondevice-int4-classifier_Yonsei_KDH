#!/usr/bin/env bash
# 라즈베리파이 실행:  bash run_pi.sh          웹캠 실시간 분류
#                    bash run_pi.sh bench    모델 5종 크기, 속도, 메모리 측정
#                    bash run_pi.sh live     30초 녹화 후 '매번 실행' 과 '화면이 바뀔 때만 실행' 비교
#                    bash run_pi.sh icon     바탕화면에 실행 아이콘 만들기
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
MODE="${1:-run}"
export PYTHONUTF8=1

# 아이콘으로 실행했을 때 오류를 읽기 전에 창이 닫히지 않게 함
fail() {
  if [ -t 0 ]; then read -r -p "엔터를 누르면 닫힙니다. " _; fi
  exit 1
}

if [ "$MODE" = "icon" ]; then
  DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
  mkdir -p "$DESK"
  {
    echo "[Desktop Entry]"
    echo "Type=Application"
    echo "Name=Object Cam"
    echo "Exec=bash \"$PWD/run_pi.sh\""
    echo "Icon=camera-web"
    echo "Terminal=true"
  } > "$DESK/object-cam.desktop"
  chmod +x "$DESK/object-cam.desktop"
  echo "바탕화면에 Object Cam 아이콘을 만들었습니다."
  exit 0
fi

# 쓸 수 있는 Python 찾기: 이 폴더의 환경 -> 가위바위보 때 만든 환경 (사용만 하고 바꾸지 않음)
CHECK='import numpy, cv2; from tflite_runtime.interpreter import Interpreter; assert numpy.__version__.startswith("1."), "numpy 1.26.4 필요"'
find_python() {
  PY=""
  for p in "$PWD/.venv311/bin/python" "$HOME/camera_test/.venv311/bin/python"; do
    if [ -x "$p" ] && "$p" -c "$CHECK" >/dev/null 2>&1; then PY="$p"; return 0; fi
  done
  return 1
}
if ! find_python; then
  echo "맞는 환경이 없어 이 폴더에 새로 만듭니다 (처음 한 번, 인터넷 필요)."
  BASE=""
  for p in "$HOME"/.pyenv/versions/3.11*/bin/python "$(command -v python3.11 || true)"; do
    if [ -n "$p" ] && [ -x "$p" ]; then BASE="$p"; break; fi
  done
  if [ -z "$BASE" ]; then
    echo "Python 3.11이 없습니다. 먼저 'pyenv install 3.11.11' 을 실행한 뒤 다시 시도하세요."
    fail
  fi
  "$BASE" -m venv .venv311 && .venv311/bin/python -m pip install -r requirements-pi.txt || fail
  if ! find_python; then
    echo "설치했지만 패키지를 불러오지 못했습니다:"
    .venv311/bin/python -c "$CHECK"
    fail
  fi
fi
echo "사용하는 Python: $PY"

if [ "$MODE" = "bench" ]; then
  "$PY" object_cam.py --bench || exit 1
  if command -v vcgencmd >/dev/null 2>&1; then vcgencmd measure_temp; vcgencmd get_throttled; fi
  exit 0
fi

if [ "$MODE" = "live" ]; then
  "$PY" live_bench.py || fail
  exit 0
fi

# SSH로 접속해도 창은 라즈베리파이 터치스크린에 띄움
if [ -n "${SSH_CONNECTION:-}" ] || [ -z "${DISPLAY:-}" ]; then
  export DISPLAY=:0
  [ -f "$HOME/.Xauthority" ] && export XAUTHORITY="$HOME/.Xauthority"
fi
export QT_QPA_PLATFORM=xcb
"$PY" object_cam.py --fullscreen
CODE=$?
if [ "$CODE" -ne 0 ]; then
  echo "비정상 종료됐습니다 (코드 $CODE)."
  echo " - 카메라 오류: ls /dev/video* 로 카메라가 보이는지 확인"
  echo " - 화면 오류(xcb/display): 라즈베리파이 바탕화면에 로그인돼 있는지 확인"
  fail
fi
