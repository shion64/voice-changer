import logging
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from mods.lan_guard import LanGuardMiddleware
from mods.origins import normalize_origins
from mods.trustedorigin import TrustedOriginMiddleware
from tts_service import MMVC_Rest_TTS
from v3_client import V3Manager

logging.basicConfig(level=os.environ.get("RVC_TTS_LOG_LEVEL", "INFO"))

port = int(os.environ.get("RVC_TTS_PORT", "18888"))
raw_origins = os.environ.get("RVC_TTS_ALLOWED_ORIGINS", "")
tts_origins = [x.strip() for x in raw_origins.split(",") if x.strip()]

manager = V3Manager()
tts = MMVC_Rest_TTS(manager)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    manager.restore_now(force=True)


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    TrustedOriginMiddleware,
    allowed_origins=[],
    port=port,
    tts_origins=tts_origins,
)
if tts_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(normalize_origins(tts_origins)),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
app.add_middleware(LanGuardMiddleware)
app.include_router(tts.router)
