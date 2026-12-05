# Prompt Reducer — Echo

A browser extension connected to a local FastAPI backend using Microsoft's [LLMLingua-2 XLM-RoBERTa Large MeetingBank model](https://huggingface.co/microsoft/llmlingua-2-xlm-roberta-large-meetingbank).

**Target length defaults to 50%**: keep approximately half of the original prompt. Choose any integer percentage from 10 to 100. The model removes less-important words; it does not generate a rewritten summary. Actual token reduction varies, especially for short prompts, and is shown after each request. Review compressed prompts before using them.

## Start the backend

Use Python 3.12. From this folder:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
./start-backend.sh
```

If `.venv` is already installed, run only `./start-backend.sh`.

The API binds to **127.0.0.1:8000**, with one model instance and one inference request at a time. The first startup downloads approximately **2.2 GB** of model weights into the Hugging Face cache. Later startups reuse the cache. The API starts immediately and `/health` reports `loading`, `ready`, or `error`; compression is available once the model is ready. Download/import errors appear in the terminal. No API key is needed.

The backend automatically selects CUDA, Apple Silicon's MPS GPU, or CPU, in that order. GPUs use float16 weights; CPU uses float32. To override the choice, set `ECHO_DEVICE=cpu`, `ECHO_DEVICE=mps`, or `ECHO_DEVICE=cuda` before starting. Both CPU and MPS have been verified on this machine. `/health` reports the selected `device`. Use one server worker to avoid loading multiple copies of the model.

Short prompts use a smaller padded sequence length instead of always processing 512 positions. Longer prompts retain LLMLingua's normal chunking. The first GPU request after startup can take several seconds to initialize kernels; subsequent requests are usually faster. Latency still depends on input length, hardware, and memory pressure. The response's `processing_ms` measures backend compression time.

- Interactive API docs: [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Model status: [127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Stop: press **Ctrl+C** in the backend terminal.

## Load or update the extension

1. Open `brave://extensions`, `chrome://extensions`, or `edge://extensions`.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select this folder, containing `manifest.json`.
4. If Echo is already installed, click its **Reload** button instead. This update adds permission to call your local backend.
5. Pin **Echo — Prompt Compressor** and open its toolbar popup.

Paste a prompt, set **Target length**, and click **Compress prompt** or press **Ctrl+Enter / Cmd+Enter**. Copy the result using **Copy**. A 100% target returns the original text exactly. Closing the popup clears its input/output; prompts are not saved. Keep the backend running while using the extension.

The popup has a fixed 420-pixel width so it renders correctly in the browser toolbar. The extension sends prompts only to `http://127.0.0.1:8000`; inference happens on your device. Hugging Face is contacted to fetch/check model files, not to process prompts. The backend does not log prompt bodies.

## API

```sh
curl http://127.0.0.1:8000/compress \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Please explain the main differences between a list and a tuple in Python, including when I should use each one.","compression_rate":0.5}'
```

`compression_rate` is a fraction **retained**, between `0.1` and `1.0`, default `0.5`. It is a target, not a guarantee of exact output length.

The response includes `compressed_prompt`, `origin_tokens`, `compressed_tokens`, the requested `compression_rate`, `actual_rate`, `reduction_percent`, `processing_ms`, and `model`. Counts use LLMLingua's `cl100k_base` tokenizer for reporting; they may differ from the tokenizer of your destination LLM.

Blank prompts and invalid rates return `422`. Inputs are limited to 20,000 characters and 4,096 reporting tokens; longer inputs are rejected instead of truncated. An unready model returns `503`, a busy model `429`, and an inference failure `500`. The extension shows these errors and never substitutes a fake compressed result. If compression would remove every word from a very short prompt, the original is returned.

## Tests

```sh
.venv/bin/python -m pip install -r backend/requirements-dev.txt
.venv/bin/python -m pytest backend/tests -q
```

These API tests use a test double; they do not download model weights. To verify actual inference, start the backend, wait for `ready`, and use the curl example or toolbar popup.

## Files

- `backend/app.py`: FastAPI routes, input validation, lifecycle, and local CORS.
- `backend/compression.py`: model loading and compression with a pinned checkpoint revision.
- `popup.html`, `popup.css`, `popup.js`: toolbar UI, target percentage, API calls, and clipboard.
- `manifest.json`: Manifest V3 popup registration and local host permission.
