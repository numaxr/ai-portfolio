# Synthetic X-ray Vision Demo

A standalone FastAPI recreation of an imaging integration: generate a radiograph-inspired test pattern, preprocess it, extract structured visual features, and return a typed REST response. **Only synthetic fixtures are accepted. This is not a medical device and does not diagnose, assess, or interpret patient images.**

## Run locally

Tested with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or run:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/fixtures/rib-pattern.png -o fixture.png
curl -sS http://127.0.0.1:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"fixture":"rib-pattern"}'
```

The two generated phantoms are `gradient` and `rib-pattern`. Preprocessing applies grayscale autocontrast, aspect-preserving bicubic resizing, and zero-padding to 256 × 256 pixels. The output reports dimensions, mean luminance and three geometric features. Offline mode uses deterministic fixture labels, **not** a learned model. No credentials or external calls are needed.

## Optional SambaNova vision mode

The adapter uses the SambaCloud [chat completion endpoint](https://docs.sambanova.ai/docs/en/integrations/vscode) with `gemma-4-31B-it`. SambaNova's [status page](https://status.sambanova.ai/) lists the model, and the [provider community example](https://community.sambanova.ai/t/gemma-4-image-in-tool-call-response/1677) demonstrates the user-message image input format. Model availability can depend on the account and change over time.

On a local machine, set `SAMBANOVA_API_KEY` securely and start the same server with `ENABLE_SAMBANOVA=1`. Then opt in on each request:

```bash
curl -sS http://127.0.0.1:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"fixture":"rib-pattern","provider":"sambanova","allow_external":true}'
```

This sends a generated PNG and fixed geometry prompt to SambaNova and may incur account usage. The service accepts no uploads, arbitrary image URLs, DICOM, or free-form prompts. Local mode never calls SambaNova. Responses from the provider must validate against a closed schema; invalid responses and timeouts surface as gateway errors, not invented findings. The live provider path was **not run against real credentials**; automated tests exercise it with a mock HTTP transport. Keep the demo bound to loopback; the repository does not include production authentication, request quotas or deployment controls.

## Tests

```bash
python -m unittest discover -s tests -v
```
