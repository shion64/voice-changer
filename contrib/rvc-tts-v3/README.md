# rvc-tts-v3

OpenAI-compatible TTS wrapper (Edge-TTS -> vcclient v3 `/ws/audio`) for Read Aloud and local/LAN use.

## Setup
1. Install `ffmpeg` and `vcclient-server` v3 (with at least one RVC v2 model selected).
2. Create venv and install dependencies:
   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
3. Copy `local.env.example` to `local.env` and set `V3_BIN` (and optionally `TTS_HOST`, `RVC_TTS_ALLOWED_ORIGINS`, `RVC_TTS_LAN_TOKEN_FILE`).
4. Start both servers:
   ```sh
   ./start-v3.sh
   ```

## Test
```sh
.venv/bin/python -m unittest discover -s tests -p "test_lan_guard.py" -v
```

## Notice
Derived in part from the V2 TTS integration in `shion64/voice-changer` (`master` branch).
