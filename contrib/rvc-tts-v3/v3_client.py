import asyncio
import atexit
import json
import logging
import os
import struct
import threading
import urllib.error
import urllib.request
from typing import Optional

import numpy as np
import websockets

logger = logging.getLogger("rvc-tts-v3")


def _parse_tts_chunk_sec() -> Optional[float]:
    raw = (os.environ.get("RVC_TTS_CHUNK_SEC") or "1.0").strip()
    if raw == "" or raw == "0" or raw.lower() in ("off", "none", "false"):
        return None
    try:
        v = float(raw)
    except ValueError:
        return 1.0
    if v <= 0.0:
        return None
    return max(0.01, min(2.00, v))


def _parse_idle_sec() -> float:
    raw = (os.environ.get("RVC_TTS_IDLE_SEC") or "45").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 45.0


class V3Manager:
    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None):
        url = (base_url or os.environ.get("RVC_V3_URL") or "http://127.0.0.1:18889").rstrip("/")
        self.base_url = url
        if url.startswith("https://"):
            self.ws_url = "wss://" + url[len("https://"):] + "/ws/audio"
        elif url.startswith("http://"):
            self.ws_url = "ws://" + url[len("http://"):] + "/ws/audio"
        else:
            raise ValueError(f"invalid RVC_V3_URL: {url}")
        self.token = token if token is not None else (os.environ.get("RVC_V3_TOKEN") or "")
        self.tts_chunk_sec = _parse_tts_chunk_sec()
        self.idle_sec = _parse_idle_sec()

        self._state_lock = threading.Lock()
        self._restore_timer: Optional[threading.Timer] = None
        self._in_convert = False
        self._gen = 0
        self._session_active = False
        self._orig_state = "stopped"
        self._orig_route: dict = {}
        self._orig_model_id: Optional[str] = None
        self._orig_chunk: Optional[float] = None
        self._switched_route = False
        self._switched_chunk = False
        self._started_by_us = False
        self._max_backlog_sec = 0.40
        atexit.register(self._atexit_restore)

    def _atexit_restore(self) -> None:
        try:
            self.restore_now(force=True)
        except Exception:
            pass

    def _req(self, method: str, path: str, body: Optional[dict] = None, timeout: float = 15.0) -> dict:
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        r = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"v3 API {method} {path} failed ({e.code}): {msg[:200]}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"v3 API 接続失敗 ({self.base_url}): {e.reason}")

    def is_ready(self) -> bool:
        try:
            st = self._req("GET", "/api/v1/status", timeout=3.0)
        except Exception:
            return False
        if not st.get("model") or st.get("state") == "error":
            return False
        sm = st.get("shared_models") or {}
        hubert = (sm.get("hubert") or {}).get("state")
        if hubert and hubert != "ready":
            return False
        return True

    def fingerprint(self) -> str:
        try:
            res = self._req("GET", "/api/v1/settings", timeout=3.0)
            st = res.get("settings") or {}
            mid = st.get("model_id")
            m = dict(st.get("model") or {})
            with self._state_lock:
                if self._session_active and self._switched_chunk and mid == self._orig_model_id and self._orig_chunk is not None:
                    m["chunk_sec"] = self._orig_chunk
            keys = ("pitch_shift", "index_ratio", "protect", "speaker_id", "chunk_sec", "context_sec")
            return repr([mid] + [m.get(k) for k in keys])
        except Exception:
            return "none"

    def _cancel_timer_locked(self) -> None:
        if self._restore_timer is not None:
            self._restore_timer.cancel()
            self._restore_timer = None

    def _schedule_restore_locked(self) -> None:
        self._cancel_timer_locked()
        if not self._session_active:
            return
        if self.idle_sec <= 0.0:
            return
        gen = self._gen
        t = threading.Timer(self.idle_sec, self._timer_restore, args=(gen,))
        t.daemon = True
        self._restore_timer = t
        t.start()

    def _timer_restore(self, expected_gen: int) -> None:
        with self._state_lock:
            if self._in_convert or self._gen != expected_gen:
                return
            self._restore_timer = None
        self.restore_now(force=False)

    def _clear_session_locked(self) -> None:
        self._session_active = False
        self._orig_state = "stopped"
        self._orig_route = {}
        self._orig_model_id = None
        self._orig_chunk = None
        self._switched_route = False
        self._switched_chunk = False
        self._started_by_us = False

    def restore_now(self, force: bool = False) -> None:
        with self._state_lock:
            self._cancel_timer_locked()
            if not self._session_active:
                return
            if self._in_convert and not force:
                return
            orig_state = self._orig_state
            orig_route = dict(self._orig_route)
            orig_model_id = self._orig_model_id
            orig_chunk = self._orig_chunk
            switched_route = self._switched_route
            switched_chunk = self._switched_chunk
            started_by_us = self._started_by_us
            self._clear_session_locked()

        try:
            cur_st = self._req("GET", "/api/v1/status", timeout=5.0)
            cur_route = cur_st.get("route") or {}
            still_tts_route = (
                cur_route.get("input") == "ws"
                and cur_route.get("output") == "ws"
                and cur_route.get("monitor_device") is None
            )
            if switched_route and not still_tts_route:
                logger.info("[TTS-V3] route changed externally; skipping auto-restore")
                return

            if orig_state == "stopped" and (started_by_us or switched_route or switched_chunk):
                self._req("POST", "/api/v1/stop?wait_ms=5000", timeout=10.0)

            if switched_chunk and orig_chunk is not None:
                cfg = self._req("GET", "/api/v1/settings", timeout=5.0).get("settings") or {}
                if cfg.get("model_id") == orig_model_id:
                    self._req("PATCH", "/api/v1/settings", {"chunk_sec": orig_chunk}, timeout=10.0)

            if switched_route:
                restore = {}
                for k in ("input", "output", "input_device", "output_device", "monitor_device"):
                    if k in orig_route:
                        restore[k] = orig_route[k]
                if restore:
                    self._req("PUT", "/api/v1/route?wait_ms=10000", restore, timeout=15.0)
        except Exception as e:
            logger.warning("[TTS-V3] failed to restore route/chunk: %s", e)

    def _ensure_tts_session(self) -> None:
        st = self._req("GET", "/api/v1/status", timeout=5.0)
        if not st.get("model"):
            raise RuntimeError("v3 でモデルが選択されていません")
        cfg = self._req("GET", "/api/v1/settings", timeout=5.0).get("settings") or {}
        cur_model = cfg.get("model_id")
        cur_chunk = (cfg.get("model") or {}).get("chunk_sec")
        try:
            self._max_backlog_sec = max(0.05, float((cfg.get("global") or {}).get("max_backlog_sec") or 0.40))
        except (TypeError, ValueError):
            self._max_backlog_sec = 0.40
        cur_route = st.get("route") or {}
        cur_state = st.get("state") or "stopped"

        with self._state_lock:
            if not self._session_active:
                self._orig_state = cur_state
                self._orig_route = dict(cur_route)
                self._orig_model_id = cur_model
                self._orig_chunk = cur_chunk
                self._switched_route = False
                self._switched_chunk = False
                self._started_by_us = False
                self._session_active = True
            elif cur_model != self._orig_model_id:
                self._orig_model_id = cur_model
                self._orig_chunk = cur_chunk
                self._switched_chunk = False

        need_route = (
            cur_route.get("input") != "ws"
            or cur_route.get("output") != "ws"
            or cur_route.get("monitor_device") is not None
        )
        need_chunk = (
            self.tts_chunk_sec is not None
            and cur_chunk is not None
            and abs(float(cur_chunk) - self.tts_chunk_sec) > 1e-4
        )

        if need_chunk and cur_state == "running":
            self._req("POST", "/api/v1/stop?wait_ms=5000", timeout=10.0)
            cur_state = "stopped"

        if need_route:
            self._req(
                "PUT",
                "/api/v1/route?wait_ms=10000",
                {"input": "ws", "output": "ws", "monitor_device": None},
                timeout=15.0,
            )
            with self._state_lock:
                self._switched_route = True

        if need_chunk:
            try:
                self._req("PATCH", "/api/v1/settings", {"chunk_sec": self.tts_chunk_sec}, timeout=10.0)
                with self._state_lock:
                    self._switched_chunk = True
                logger.info("[TTS-V3] switched chunk_sec %s -> %s (model=%s)", cur_chunk, self.tts_chunk_sec, cur_model)
            except Exception as e:
                logger.warning("[TTS-V3] failed to set chunk_sec=%s: %s", self.tts_chunk_sec, e)

        if cur_state != "running" or need_route or need_chunk:
            self._req("POST", "/api/v1/start?wait_ms=30000", timeout=35.0)
            with self._state_lock:
                self._started_by_us = True

    def convert_offline(self, pcm: np.ndarray, rate: int, pad_sec: Optional[float] = None):
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return arr, int(rate)
        if pad_sec is None:
            try:
                pad_sec = float(os.environ.get("RVC_OFFLINE_PAD_SEC", "0.5"))
            except ValueError:
                pad_sec = 0.5
        pad_sec = max(0.0, min(float(pad_sec), 3.0))

        with self._state_lock:
            self._cancel_timer_locked()
            self._in_convert = True
            self._gen += 1
        try:
            return asyncio.run(self._convert_ws(arr, int(rate), pad_sec))
        finally:
            if self.idle_sec <= 0.0:
                with self._state_lock:
                    self._in_convert = False
                self.restore_now(force=True)
            else:
                with self._state_lock:
                    self._in_convert = False
                    self._schedule_restore_locked()

    async def _convert_ws(self, pcm: np.ndarray, rate: int, pad_sec: float):
        self._ensure_tts_session()

        ws_url = self.ws_url
        if self.token:
            sep = "&" if "?" in ws_url else "?"
            ws_url = f"{ws_url}{sep}token={self.token}"

        async with websockets.connect(ws_url, max_size=None, open_timeout=10, close_timeout=5) as ws:
            hello = {
                "type": "hello",
                "sample_rate": rate,
                "format": "i16",
                "channels": 1,
                "out_sample_rate": rate,
                "out_format": "i16",
            }
            await ws.send(json.dumps(hello))
            ready_raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            if not isinstance(ready_raw, str):
                raise RuntimeError("v3 /ws/audio: unexpected binary handshake")
            ready = json.loads(ready_raw)
            if ready.get("type") == "error":
                raise RuntimeError(f"v3 /ws/audio error: {ready.get(chr(109)+chr(101)+chr(115)+chr(115)+chr(97)+chr(103)+chr(101))}")
            if ready.get("type") != "ready":
                raise RuntimeError(f"v3 /ws/audio unexpected reply: {ready}")

            chunk_sec = float(ready.get("chunk_sec") or 0.08)
            out_rate = int(ready.get("out_sample_rate") or rate)
            backlog = float(self._max_backlog_sec)
            lead = int(round(pad_sec * rate))
            target_extra_sec = chunk_sec + 0.25
            tail_sec = max(max(0.5, pad_sec), target_extra_sec + chunk_sec * 1.2 + 0.2)
            tail = int(round(tail_sec * rate))
            send_pcm = np.concatenate([
                np.zeros(lead, dtype="<i2"),
                pcm.astype("<i2", copy=False),
                np.zeros(tail, dtype="<i2"),
            ])
            target_end = min(len(send_pcm), lead + len(pcm) + int(round(target_extra_sec * rate)))
            max_inflight_sec = chunk_sec + min(0.25, max(0.05, backlog - 0.15))
            max_inflight = max(240, int(round(max_inflight_sec * rate)))
            send_step = max(240, int(round(min(0.08, max(0.02, chunk_sec / 4.0)) * rate)))
            send_step = min(send_step, max_inflight)

            chunks = []
            rx_end = 0
            pos = 0
            dropped = 0
            done = asyncio.Event()

            async def receiver():
                nonlocal rx_end, dropped
                while True:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    except asyncio.TimeoutError:
                        raise RuntimeError(
                            f"v3 /ws/audio recv timeout: pos={pos} rx_end={rx_end} target_end={target_end} total={len(send_pcm)} dropped={dropped} chunk_sec={chunk_sec}"
                        )
                    if isinstance(msg, str):
                        try:
                            ev = json.loads(msg)
                        except Exception:
                            continue
                        if ev.get("type") == "error":
                            raise RuntimeError(f"v3 /ws/audio error: {ev.get(chr(109)+chr(101)+chr(115)+chr(115)+chr(97)+chr(103)+chr(101))}")
                        continue
                    if isinstance(msg, bytes) and len(msg) >= 24:
                        _, n_samples, input_end, drp = struct.unpack_from("<IIQQ", msg, 0)
                        payload = msg[24:]
                        expected = n_samples * 2
                        if n_samples > 0 and len(payload) >= expected:
                            chunks.append(np.frombuffer(payload[:expected], dtype="<i2").copy())
                        if input_end > rx_end:
                            rx_end = input_end
                        if drp > dropped:
                            dropped = drp
                        if rx_end >= target_end:
                            done.set()
                            return

            async def sender():
                nonlocal pos
                while pos < len(send_pcm) and not done.is_set():
                    step = min(send_step, len(send_pcm) - pos)
                    while ((pos - rx_end) + step) > max_inflight and not done.is_set():
                        await asyncio.sleep(0.005)
                    if done.is_set():
                        return
                    end = pos + step
                    await ws.send(send_pcm[pos:end].tobytes())
                    pos = end
                    await asyncio.sleep(0)

            try:
                await asyncio.wait_for(asyncio.gather(sender(), receiver()), timeout=90.0)
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"v3 /ws/audio overall timeout: pos={pos} rx_end={rx_end} target_end={target_end} total={len(send_pcm)} dropped={dropped} chunk_sec={chunk_sec}"
                )
            if dropped > 0:
                logger.warning("[TTS-V3] ws dropped=%d samples", dropped)
            if not chunks:
                return np.zeros(0, dtype=np.int16), out_rate
            return np.concatenate(chunks).astype(np.int16, copy=False), out_rate
