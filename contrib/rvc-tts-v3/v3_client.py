import asyncio
import json
import logging
import os
import struct
import urllib.error
import urllib.request
from typing import Optional

import numpy as np
import websockets

logger = logging.getLogger("rvc-tts-v3")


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
            m = st.get("model") or {}
            keys = ("pitch_shift", "index_ratio", "protect", "speaker_id", "chunk_sec", "context_sec")
            return repr([mid] + [m.get(k) for k in keys])
        except Exception:
            return "none"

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
        return asyncio.run(self._convert_ws(arr, int(rate), pad_sec))

    async def _convert_ws(self, pcm: np.ndarray, rate: int, pad_sec: float):
        st = self._req("GET", "/api/v1/status", timeout=5.0)
        if not st.get("model"):
            raise RuntimeError("v3 でモデルが選択されていません")
        orig_route = st.get("route") or {}
        orig_state = st.get("state") or "stopped"
        need_switch = (
            orig_route.get("input") != "ws"
            or orig_route.get("output") != "ws"
            or orig_route.get("monitor_device") is not None
        )
        switched = False
        started_by_us = False
        try:
            if need_switch:
                self._req(
                    "PUT",
                    "/api/v1/route?wait_ms=10000",
                    {"input": "ws", "output": "ws", "monitor_device": None},
                    timeout=15.0,
                )
                switched = True
            if orig_state != "running" or need_switch:
                self._req("POST", "/api/v1/start?wait_ms=30000", timeout=35.0)
                started_by_us = True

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
                lead = int(round(pad_sec * rate))
                tail = int(round((max(0.5, pad_sec) + max(0.5, chunk_sec * 3.0)) * rate))
                send_pcm = np.concatenate([
                    np.zeros(lead, dtype="<i2"),
                    pcm.astype("<i2", copy=False),
                    np.zeros(tail, dtype="<i2"),
                ])
                target_end = min(len(send_pcm), lead + len(pcm) + int(round((chunk_sec * 2.0 + 0.15) * rate)))
                send_step = max(240, int(round(min(0.04, max(0.01, chunk_sec / 2.0)) * rate)))
                max_inflight = int(round(max(chunk_sec * 2.0, 0.30) * rate))

                chunks = []
                rx_end = 0
                dropped = 0
                done = asyncio.Event()

                async def receiver():
                    nonlocal rx_end, dropped
                    while True:
                        msg = await asyncio.wait_for(ws.recv(), timeout=30.0)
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
                    pos = 0
                    while pos < len(send_pcm) and not done.is_set():
                        while (pos - rx_end) > max_inflight and not done.is_set():
                            await asyncio.sleep(0.005)
                        if done.is_set():
                            return
                        end = min(pos + send_step, len(send_pcm))
                        await ws.send(send_pcm[pos:end].tobytes())
                        pos = end
                        await asyncio.sleep(0)

                await asyncio.wait_for(asyncio.gather(sender(), receiver()), timeout=90.0)
                if dropped > 0:
                    logger.warning("[TTS-V3] ws dropped=%d samples", dropped)
                if not chunks:
                    return np.zeros(0, dtype=np.int16), out_rate
                return np.concatenate(chunks).astype(np.int16, copy=False), out_rate
        finally:
            try:
                if orig_state == "stopped" and (started_by_us or switched):
                    self._req("POST", "/api/v1/stop?wait_ms=5000", timeout=10.0)
                if switched:
                    restore = {}
                    for k in ("input", "output", "input_device", "output_device", "monitor_device"):
                        if k in orig_route:
                            restore[k] = orig_route[k]
                    self._req("PUT", "/api/v1/route?wait_ms=10000", restore, timeout=15.0)
            except Exception as e:
                logger.warning("[TTS-V3] failed to restore route: %s", e)
