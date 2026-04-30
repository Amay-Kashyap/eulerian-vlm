#!/usr/bin/env bash

set -euo pipefail

BOOTSTRAP=0
if [[ "${1:-}" == "--bootstrap" ]]; then
  BOOTSTRAP=1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$ROOT_DIR/eulerian-ui"
BACKEND_ENV_FILE="$ROOT_DIR/.env"
FRONTEND_ENV_FILE="$FRONTEND_DIR/.env.local"
BACKEND_PYTHON="$ROOT_DIR/.venv/bin/python"
BACKEND_PID=""

cleanup() {
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
  fi
}

require_command() {
  local command_name="$1"
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Missing required command: $command_name" >&2
    exit 1
  fi
}

read_openai_key() {
  local key_line
  key_line="$(grep -E '^[[:space:]]*OPENAI_API_KEY[[:space:]]*=' "$BACKEND_ENV_FILE" | head -n 1 || true)"
  if [[ -z "$key_line" ]]; then
    echo ""
    return
  fi

  key_line="${key_line#*=}"
  key_line="${key_line#"${key_line%%[![:space:]]*}"}"
  key_line="${key_line%"${key_line##*[![:space:]]}"}"
  printf '%s' "$key_line"
}

trap cleanup EXIT INT TERM

if [[ ! -f "$BACKEND_ENV_FILE" ]]; then
  echo "Missing backend env file: $BACKEND_ENV_FILE" >&2
  exit 1
fi

if [[ ! -f "$FRONTEND_ENV_FILE" ]]; then
  echo "Missing frontend env file: $FRONTEND_ENV_FILE" >&2
  exit 1
fi

OPENAI_KEY="$(read_openai_key)"
case "$OPENAI_KEY" in
  ""|"replace_me_with_your_openai_api_key"|"PASTE_OPENAI_API_KEY_HERE"|"your_real_openai_key"|"sk-proj-...")
    echo "Edit $BACKEND_ENV_FILE and set OPENAI_API_KEY before starting the app." >&2
    exit 1
    ;;
esac

require_command python3
require_command npm

if [[ "$BOOTSTRAP" == "1" && ! -x "$BACKEND_PYTHON" ]]; then
  echo "Creating virtual environment and installing backend dependencies..."
  python3 -m venv "$ROOT_DIR/.venv"
  "$BACKEND_PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"
fi

if [[ ! -x "$BACKEND_PYTHON" ]]; then
  echo "Missing backend virtualenv. Run ./start-local.sh --bootstrap once, or create .venv manually." >&2
  exit 1
fi

if [[ "$BOOTSTRAP" == "1" && ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  (
    cd "$FRONTEND_DIR"
    npm install
  )
fi

echo "Starting backend on http://localhost:8000 ..."
(
  cd "$ROOT_DIR"
  "$BACKEND_PYTHON" -m uvicorn main:app --reload --port 8000
) &
BACKEND_PID=$!

echo "Starting frontend on http://localhost:5173 ..."
cd "$FRONTEND_DIR"
npm run dev
