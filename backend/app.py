import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from .compression import (
    MODEL_NAME,
    MAX_PROMPT_TOKENS,
    CompressionService,
    ModelBusy,
    ModelUnavailable,
    PromptTooLong,
)


class CompressionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: StrictStr = Field(min_length=1, max_length=20_000)
    compression_rate: float = Field(
        default=0.5,
        ge=0.1,
        le=1.0,
        strict=True,
        description="Fraction of the prompt to retain; 0.5 targets roughly 50% length.",
    )

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a non-empty prompt.")
        return value


class CompressionResponse(BaseModel):
    compressed_prompt: str
    origin_tokens: int
    compressed_tokens: int
    compression_rate: float
    actual_rate: float
    reduction_percent: float
    processing_ms: float
    model: str


class HealthResponse(BaseModel):
    status: Literal["loading", "ready", "error"]
    model: str
    max_prompt_tokens: int
    device: str | None


def create_app(service: CompressionService | None = None) -> FastAPI:
    service = service if service is not None else CompressionService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loading = asyncio.create_task(asyncio.to_thread(service.load))
        try:
            yield
        finally:
            await loading

    app = FastAPI(
        title="Echo Local Prompt Compression",
        version="2.0.0",
        description="LLMLingua-2 compression. Target length is approximate, not a rewriting instruction.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"(?:chrome-extension://[a-p]{32}|http://(?:127\.0\.0\.1|localhost)(?::[0-9]+)?)",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {
            "status": service.status,
            "model": MODEL_NAME,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "device": service.device,
        }

    @app.post("/compress", response_model=CompressionResponse)
    def compress(request: CompressionRequest):
        # FastAPI runs this synchronous inference route in its thread pool.
        try:
            return service.compress(request.prompt, request.compression_rate)
        except ModelUnavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ModelBusy as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
        except PromptTooLong as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            logging.getLogger("uvicorn.error").exception("Prompt compression failed.")
            raise HTTPException(
                status_code=500, detail="Compression failed. Check the backend terminal."
            ) from error

    return app


app = create_app()
