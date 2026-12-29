#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
COMFY_DIR="${COMFY_DIR:-/tmp/ComfyUI}"

echo "==> [1/3] Frontend syntax & unit tests (Node)"
for f in \
  "$ROOT_DIR/web/moss_theme_tokens.js" \
  "$ROOT_DIR/web/moss_theme.js" \
  "$ROOT_DIR/web/preset_manager_logic.js" \
  "$ROOT_DIR/web/preset_manager.js" \
  "$ROOT_DIR/web/generation_control.js" \
  "$ROOT_DIR/web/repaint_studio.js" \
  "$ROOT_DIR/web/preset_controls.js" \
  "$ROOT_DIR/web/scope_layers.js"; do
  node --check "$f"
done
node --test "$ROOT_DIR"/tests/*.test.mjs

echo "==> [2/3] Ensuring shallow ComfyUI checkout for comfy_api imports"
if [ ! -d "$COMFY_DIR/comfy_api" ]; then
  git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$COMFY_DIR"
fi

if ! python3 -c "import av, aiohttp, psutil, pydantic, yaml, safetensors" >/dev/null 2>&1; then
  echo "==> Installing missing ComfyUI & plugin Python test dependencies (keeping existing torch)"
  grep -Ev '^\s*(#|$|(torch|torchvision|torchaudio|PyOpenGL|comfy-angle|comfyui-frontend-package|comfyui-workflow-templates|comfyui-embedded-docs)([<>=!~ ]|$))' \
    "$COMFY_DIR/requirements.txt" > /tmp/comfy_ci_requirements.txt
  python3 -m pip install -r /tmp/comfy_ci_requirements.txt -r "$ROOT_DIR/requirements.txt"
fi

echo "==> [3/3] Backend unit tests (Python)"
PYTHONPATH="$PARENT_DIR:$COMFY_DIR:${PYTHONPATH:-}" python3 -m unittest discover -s "$ROOT_DIR/tests" -p "test_*.py" -v
