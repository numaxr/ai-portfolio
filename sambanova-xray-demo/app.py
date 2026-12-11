"""Non-clinical synthetic radiograph image workflow demo."""
import base64
import io
import json
import os
from dataclasses import dataclass
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Response
from PIL import Image, ImageDraw, ImageOps, ImageStat
from pydantic import BaseModel, ConfigDict, Field, ValidationError

DISCLAIMER = "Synthetic phantom only. Not a medical device or a diagnostic service."
ENDPOINT = "https://api.sambanova.ai/v1/chat/completions"
MODEL = "gemma-4-31B-it"
Fixture = Literal["gradient", "rib-pattern"]


def fixture_image(name: Fixture) -> Image.Image:
    image = Image.new("L", (320, 240))
    draw = ImageDraw.Draw(image)
    for x in range(image.width):
        draw.line((x, 0, x, image.height), fill=25 + x * 105 // image.width)
    if name == "rib-pattern":
        for y in range(38, 203, 24):
            draw.arc((45, y - 10, 155, y + 34), 190, 345, fill=205, width=5)
            draw.arc((165, y - 10, 275, y + 34), 195, 350, fill=220, width=5)
        draw.rounded_rectangle((155, 25, 165, 215), radius=4, fill=178)
    return image


def png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def preprocess(image: Image.Image) -> Image.Image:
    gray = ImageOps.autocontrast(image.convert("L"), cutoff=1)
    resized = ImageOps.contain(gray, (256, 256), method=Image.Resampling.BICUBIC)
    canvas = Image.new("L", (256, 256), color=0)
    canvas.paste(resized, ((256 - resized.width) // 2, (256 - resized.height) // 2))
    return canvas


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fixture: Fixture = "rib-pattern"
    provider: Literal["offline", "sambanova"] = "offline"
    allow_external: bool = False


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    curved_lines: Literal["present", "absent", "uncertain"]
    central_bar: Literal["present", "absent", "uncertain"]
    lighting: Literal["uniform", "gradient", "uncertain"]


class Report(BaseModel):
    fixture: Fixture
    provider: Literal["offline", "sambanova"]
    model: str
    width: int
    height: int
    mean_luminance: float = Field(ge=0, le=255)
    features: Features
    disclaimer: str = DISCLAIMER


@dataclass(frozen=True)
class Settings:
    cloud_enabled: bool = False
    api_key: str = ""


def extract_features(name: Fixture) -> Features:
    # Offline fixture oracle: this does not pretend to be a learned model.
    return Features(
        curved_lines="present" if name == "rib-pattern" else "absent",
        central_bar="present" if name == "rib-pattern" else "absent",
        lighting="gradient",
    )


def samba_features(fixture: Fixture, api_key: str, transport=None) -> Features:
    # Only a fixture name crosses this function boundary; no uploads/URLs are accepted.
    encoded = base64.b64encode(png(preprocess(fixture_image(fixture)).convert("RGB"))).decode("ascii")
    prompt = (
        "This is a computer-generated grayscale test pattern, not a medical image. "
        "Describe its visual geometry only. Return exactly one JSON object with three keys: "
        'curved_lines and central_bar (each "present", "absent", or "uncertain"), '
        'and lighting ("uniform", "gradient", or "uncertain"). No markdown or additional keys.'
    )
    payload = {
        "model": MODEL, "temperature": 0, "max_tokens": 200, "stream": False,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]}],
    }
    try:
        with httpx.Client(timeout=12.0, trust_env=False, transport=transport) as client:
            response = client.post(ENDPOINT, json=payload,
                                   headers={"Authorization": f"Bearer {api_key}"})
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return Features.model_validate_json(content)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "The vision provider timed out.") from exc
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, TypeError, ValidationError) as exc:
        raise HTTPException(502, "The vision provider did not return valid features.") from exc


def create_app(settings: Settings | None = None, transport=None) -> FastAPI:
    if settings is None:
        settings = Settings(os.getenv("ENABLE_SAMBANOVA", "") == "1", os.getenv("SAMBANOVA_API_KEY", ""))
    api = FastAPI(title="Synthetic X-ray Vision Demo", version="1.0.0", description=DISCLAIMER)

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/v1/fixtures/{fixture}.png", response_class=Response,
             responses={200: {"content": {"image/png": {}}}})
    def preview(fixture: Fixture):
        image = preprocess(fixture_image(fixture))
        return Response(png(image), media_type="image/png")

    @api.post("/v1/analyze", response_model=Report)
    def analyze(request: Request):
        image = preprocess(fixture_image(request.fixture))
        if request.provider == "sambanova":
            if not request.allow_external:
                raise HTTPException(403, "Explicit allow_external is required.")
            if not settings.cloud_enabled or not settings.api_key:
                raise HTTPException(503, "SambaNova mode is not configured.")
            model = MODEL
            features = samba_features(request.fixture, settings.api_key, transport)
        else:
            model = "offline-fixture-oracle"
            features = extract_features(request.fixture)
        return Report(
            fixture=request.fixture, provider=request.provider, model=model,
            width=image.width, height=image.height,
            mean_luminance=round(ImageStat.Stat(image).mean[0], 3),
            features=features,
        )

    return api


app = create_app()
