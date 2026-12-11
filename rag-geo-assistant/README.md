# Palermo RAG Geo-Assistant

A terminal-based, location-aware guide to seven landmarks in Palermo. It retrieves original editorial summaries backed by local institutional sources and gives a source link for every note. It runs offline by default, with no account, API key, location permission, or language-model download.

This is an independent portfolio recreation, not a city service or an employer application.

## Quick start

Tested with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python geo_assistant.py "Where is the opera house?"
```

Example:

```text
- Teatro Massimo is Palermo's opera house on Piazza Verdi. It is a useful landmark at the northern end of the historic stretch of Via Maqueda. [massimo]
[massimo] Teatro Massimo: https://www.comune.palermo.it/vivere-il-comune/luoghi/teatro-massimo-vittorio-emanuele-2/
City context: Palermo; Bundled Palermo city center (approximate)
```

Run `python geo_assistant.py` for conversation, or add `--json` to a single question for machine-readable output. For example, ask “Tell me about Ballarò,” then “Where is it?” Type `/quit` to leave. Follow-ups reuse the last cited records, not an unrestricted chat log.

## How it works

1. **Resolve the city.** The offline gazetteer contains Palermo, Italy. `--online-geocode` explicitly calls the [Open-Meteo geocoding API](https://open-meteo.com/en/docs/geocoding-api) with just the public city name and an Italian country filter. The assistant checks the match and falls back to the bundled city point if the service fails. Geocoding is city centering, not device location, address lookup, or routing.
2. **Retrieve.** A LangChain runnable ranks a seven-document corpus using accent-normalized word overlap, aliases, and title matches. It returns up to three sources or declines when relevance is too low. This small, transparent index is lexical, not a vector or embedding service.
3. **Answer.** A second LangChain runnable returns verbatim snippets from the original bundled summaries, with links. If opted in, it first asks a local LLM to synthesize an answer from those records. It rejects missing or unknown citation IDs and uses extracts instead. Valid IDs show that the model referenced a retrieved record; they do not prove every generated statement true.

The source notes are original paraphrases, not scraped site text. Corpus records include direct sources; Open-Meteo geocoder data is from GeoNames. Consult Open-Meteo's terms and attribution requirements before any deployment.

### Optional: live geocoder

```bash
python geo_assistant.py --online-geocode --json "What is the botanical garden?"
```

Open-Meteo receives the string “Palermo,” a country/language filter, and normal network metadata such as an IP address. Questions, conversation history, coordinates supplied by users, and private addresses are not sent. The program does not write conversation history or enable external tracing.

### Optional: local model

Install Ollama, download a local model, and disable Ollama cloud features before sending any questions. Follow the [Ollama local-only setup](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) and confirm its logs say cloud is disabled. Start it bound to the local machine and run:

```bash
python geo_assistant.py --ollama-model gemma3:1b "Explain the Royal Palace and its chapel."
```

Requests go only to `127.0.0.1:11434` without HTTP redirects or proxies. The program cannot verify how a separately installed local service is configured. Use only a trusted Ollama server in local-only mode; the question and selected evidence are sent to it. If generation is unavailable, the cited extractive answer still works.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests exercise actual CLI JSON and interactive use, retrieval and citations, offline defaults, mocked live geocoding and Ollama, and fallback behavior. Network credentials and model weights are not needed in CI.

## Limits

Palermo only. The corpus is too small for general travel advice, real-time schedules, prices, accessibility, directions, or safety guarantees. Retrieval is mostly English with some Italian aliases. The default answer is an extract, not a generated answer; the optional model's synthesis is experimental. Check the linked venue before making plans.
