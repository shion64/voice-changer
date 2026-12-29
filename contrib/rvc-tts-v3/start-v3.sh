#!/bin/sh
set -eu

base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -r "$base/local.env" ]; then
    set -a
    . "$base/local.env"
    set +a
fi

v3_bin="${V3_BIN:-vcclient-server}"
v3_port="${V3_PORT:-18889}"
tts_host="${TTS_HOST:-127.0.0.1}"
tts_port="${TTS_PORT:-18888}"
v3_data_dir="${V3_DATA_DIR:-}"
v3_url="http://127.0.0.1:${v3_port}"
v3_status_url="${v3_url}/api/v1/status"
v3_log="${V3_LOG:-${v3_data_dir:-$HOME/.local/share/vcclient}/logs/launcher-${v3_port}.log}"
token_file="${RVC_TTS_LAN_TOKEN_FILE:-$HOME/.config/rvc-tts-lan-token}"
v3_pid=""
tts_pid=""

cleanup() {
    if [ -n "$tts_pid" ]; then
        if kill -0 "$tts_pid" 2>/dev/null; then
            kill -TERM "$tts_pid" 2>/dev/null || true
            wait "$tts_pid" 2>/dev/null || true
        fi
        tts_pid=""
    fi
    if [ -n "$v3_pid" ]; then
        if kill -0 "$v3_pid" 2>/dev/null; then
            sleep 0.5
            echo "Stopping vcclient-server (pid=$v3_pid)..."
            kill "$v3_pid" 2>/dev/null || true
            wait "$v3_pid" 2>/dev/null || true
        fi
        v3_pid=""
    fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM HUP

if curl -fsS --max-time 1 "$v3_status_url" >/dev/null 2>&1; then
    echo "vcclient-server already running on 127.0.0.1:${v3_port}"
else
    if [ ! -x "$v3_bin" ] && ! command -v "$v3_bin" >/dev/null 2>&1; then
        echo "ERROR: vcclient-server not found/executable: $v3_bin" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$v3_log")"
    echo "Starting vcclient-server on ${v3_url}/ ..."
    set -- --port "$v3_port"
    if [ -n "${V3_WEB_DIR:-}" ]; then
        set -- "$@" --web-dir "$V3_WEB_DIR"
    fi
    if [ -n "$v3_data_dir" ]; then
        set -- "$@" --data-dir "$v3_data_dir"
    fi
    "$base/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$v3_bin" "$@" >"$v3_log" 2>&1 </dev/null &
    v3_pid=$!
    ready=0
    i=1
    while [ "$i" -le 30 ]; do
        if ! kill -0 "$v3_pid" 2>/dev/null; then
            echo "ERROR: vcclient-server exited early. log:"
            tail -n 20 -- "$v3_log" 2>/dev/null || true
            exit 1
        fi
        if curl -fsS --max-time 1 "$v3_status_url" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 0.5
        i=$((i + 1))
    done
    if [ "$ready" -ne 1 ]; then
        echo "ERROR: vcclient-server startup timeout. log:"
        tail -n 20 -- "$v3_log" 2>/dev/null || true
        exit 1
    fi
fi

lan_token=""
if [ -r "$token_file" ]; then
    lan_token=$(tr -d ' \t\r\n' < "$token_file")
fi

lan_gw=$(ip -4 -o route show default 2>/dev/null | head -n 1 | cut -d' ' -f3 || true)
lan_cidr=""
if [ -n "$lan_gw" ]; then
    lan_cidr="${lan_gw}/32"
fi

export RVC_V3_URL="$v3_url"
export RVC_TTS_PORT="$tts_port"
export RVC_TTS_ALLOWED_ORIGINS="${RVC_TTS_ALLOWED_ORIGINS:-}"
export RVC_OFFLINE_PAD_SEC="${RVC_OFFLINE_PAD_SEC:-0.5}"
export RVC_TTS_LAN_TOKEN="$lan_token"
export RVC_TTS_LAN_CIDR="$lan_cidr"

echo "v3 UI:  ${v3_url}/"
echo "TTS UI: http://127.0.0.1:${tts_port}/tts"
echo "Stop both with Ctrl+C."
cd -- "$base"
"$base/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$base/.venv/bin/python" -m uvicorn app:app --host "$tts_host" --port "$tts_port" </dev/null &
tts_pid=$!
wait "$tts_pid" || true
tts_pid=""
