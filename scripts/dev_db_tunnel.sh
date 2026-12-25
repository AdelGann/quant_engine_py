#!/usr/bin/env bash
# Túnel SSH al PostgreSQL remoto — SOLO entorno dev (APP_ENV=dev).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.env"

get_env() {
  local key="$1" default="${2:-}"
  local val="${!key:-}"
  if [ -z "$val" ] && [ -f "$ENV_FILE" ]; then
    val="$(grep -E "^${key}=" "$ENV_FILE" | tail -1 | cut -d= -f2- | tr -d '"' | tr -d "'" || true)"
  fi
  echo "${val:-$default}"
}

APP_ENV_VALUE="$(get_env APP_ENV dev)"
if [ "$APP_ENV_VALUE" != "dev" ]; then
  echo "[dev-db-tunnel] APP_ENV='${APP_ENV_VALUE}': este túnel solo funciona en entorno dev. Abortando." >&2
  exit 1
fi

SSH_HOST="$(get_env DEV_DB_SSH_HOST 192.168.0.183)"
SSH_USER="$(get_env DEV_DB_SSH_USER adelgannem)"
SSH_PORT="$(get_env DEV_DB_SSH_PORT 22)"
LOCAL_PORT="$(get_env DEV_DB_LOCAL_PORT 15432)"
REMOTE_HOST="$(get_env DEV_DB_REMOTE_HOST 127.0.0.1)"
REMOTE_PORT="$(get_env DEV_DB_REMOTE_PORT 5432)"

if ss -ltn 2>/dev/null | grep -qE "[:.]${LOCAL_PORT}[[:space:]]"; then
  echo "[dev-db-tunnel] El puerto local ${LOCAL_PORT} ya está en uso (¿el túnel ya está corriendo?)." >&2
  exit 1
fi

SSH_PASSWORD="$(get_env DEV_DB_SSH_PASSWORD "")"
USE_SSHPASS=0

if ! ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new \
    -p "$SSH_PORT" "${SSH_USER}@${SSH_HOST}" true >/dev/null 2>&1; then
  if [ -n "$SSH_PASSWORD" ] && command -v sshpass >/dev/null 2>&1; then
    USE_SSHPASS=1
    if ! SSHPASS="$SSH_PASSWORD" sshpass -e ssh \
      -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new \
      -o PreferredAuthentications=password -o PubkeyAuthentication=no \
      -p "$SSH_PORT" "${SSH_USER}@${SSH_HOST}" true >/dev/null 2>&1; then
      echo "[dev-db-tunnel] La contraseña SSH (DEV_DB_SSH_PASSWORD) no funcionó." >&2
      exit 1
    fi
    echo "[dev-db-tunnel] Autenticando con contraseña SSH (sshpass)."
  else
    cat >&2 <<MSG
[dev-db-tunnel] No hay acceso SSH por llave a ${SSH_USER}@${SSH_HOST}:${SSH_PORT}.
Autorizá tu llave una vez (te pide la contraseña del servidor):
  ssh-copy-id -i ~/.ssh/id_ed25519.pub -p ${SSH_PORT} ${SSH_USER}@${SSH_HOST}
Después probá:  ssh -p ${SSH_PORT} ${SSH_USER}@${SSH_HOST} 'echo ok'
MSG
    exit 1
  fi
fi

child=""
cleanup() {
  if [ -n "$child" ]; then kill "$child" 2>/dev/null || true; fi
  exit 0
}
trap cleanup INT TERM

echo "[dev-db-tunnel] ${APP_ENV_VALUE}: 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:${REMOTE_PORT} vía ${SSH_USER}@${SSH_HOST}:${SSH_PORT}"
echo "[dev-db-tunnel] Ctrl+C para cerrar."
while true; do
  SSH_OPTS=(
    -o ExitOnForwardFailure=yes
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=3
    -o ConnectTimeout=10
  )
  if [ "$USE_SSHPASS" = "1" ]; then
    SSH_OPTS+=(-o PreferredAuthentications=password -o PubkeyAuthentication=no)
    SSHPASS="$SSH_PASSWORD" sshpass -e ssh -N -T "${SSH_OPTS[@]}" \
      -L "127.0.0.1:${LOCAL_PORT}:${REMOTE_HOST}:${REMOTE_PORT}" \
      -p "$SSH_PORT" "${SSH_USER}@${SSH_HOST}" &
  else
    SSH_OPTS+=(-o BatchMode=yes)
    ssh -N -T "${SSH_OPTS[@]}" \
      -L "127.0.0.1:${LOCAL_PORT}:${REMOTE_HOST}:${REMOTE_PORT}" \
      -p "$SSH_PORT" "${SSH_USER}@${SSH_HOST}" &
  fi
  child=$!
  set +e
  wait "$child"
  code=$?
  set -e
  echo "[dev-db-tunnel] túnel cerrado (código ${code}); reconectando en 3s…"
  sleep 3
done
