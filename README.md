# Emotion Stream Service

Emotion Stream turns a set of HuBERT + WavLM + Gemma adapters into a FastAPI
service that can score the anger level of speech in real time (microphone
streaming) or from uploaded clips.

The training recipe lives outside of this repo; here we focus on inference,
loading the adapters you published to Hugging Face and exposing a simple API
around them.

## Features

- Loads the HuBERT / WavLM encoders and Gemma LLM with their LoRA adapters
  directly from Hugging Face at start-up or on demand.
- Provides a microphone streaming pipeline that continually estimates anger and
  exposes status/history via REST and WebSockets.
- Accepts short audio uploads (≤ 20 s) and returns an anger score immediately.
- Includes smoothing, resampling, and buffering utilities tailored for speech
  emotions work.

## Project Layout

```
.
├── main.py               # FastAPI application entrypoint
├── src/
│   ├── eaa.py            # Model loading, waveform inference, streaming logic
│   └── audio_stream.py   # Microphone capture + background processing helpers
└── pyproject.toml        # Poetry/uv compatible project definition
```

## Requirements

- Python 3.11+ (project metadata targets 3.13, newer releases are fine).
- A CUDA-capable GPU is strongly recommended though CPU inference works.
- `sounddevice` has native system dependencies (PortAudio). Install them via
  your package manager (`brew install portaudio`, `apt install portaudio19-dev`, etc.).
- Access to the Hugging Face repositories that host your LoRA adapters and
  fusion head.

### Python dependencies

Install with your preferred tool. Examples:

```bash
# using uv (recommended because uv.lock is checked in)
uv sync

# or vanilla pip inside a virtual environment
pip install -e .
```

If you rely on private Hugging Face repos set `HF_TOKEN` in your environment
before running the service.

## Configuration

Environment variables tweak runtime behaviour. All are optional:

| Variable                                                         | Description                                                         |
| ---------------------------------------------------------------- | ------------------------------------------------------------------- |
| `EAA_HF_USER`                                                    | Hugging Face user/org that owns the adapters (default `marccgrau`). |
| `EAA_REPO_SEM`, `EAA_REPO_AC`, `EAA_REPO_LLM`, `EAA_REPO_FUSION` | Override adapter repo IDs.                                          |
| `EAA_LAZY_LOAD`                                                  | Set to `1` to defer model loading until first request.              |
| `EAA_WINDOW_SEC`, `EAA_HOP_SEC`, `EAA_EMA_ALPHA`                 | Streaming window/hop (seconds) and EMA smoothing factor.            |
| `EAA_BLOCK_SECONDS`                                              | Microphone block size fed to PortAudio.                             |
| `EAA_HISTORY`                                                    | Number of past streaming predictions to retain.                     |
| `EAA_MIC_DEVICE`                                                 | Integer id of the input device; leave unset for system default.     |
| `EAA_INPUT_SR`                                                   | Force microphone input sample rate (defaults to device default).    |
| `EAA_LOG_LEVEL`                                                  | Python logging level (e.g. `DEBUG`).                                |

## Running the Service

Launch the API with uvicorn once dependencies are installed:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

By default the model loads during startup. With `EAA_LAZY_LOAD=1` the first
request to `/stream/start` or `/infer/file` will trigger the download and
assembly of the adapters, which may take several minutes the first time.

### Verifying health

- `GET /health` — returns `{ "status": "ok" }` when the server is alive.
- `GET /status` — reports whether the model is loaded and whether streaming is running.

## Streaming Workflow

1. (Optional) set microphone overrides via env variables (see above).
2. `POST /stream/start`
   - Starts the microphone capture thread and begins producing anger scores.
3. `GET /anger/latest`
   - Returns the most recent raw + smoothed scores (HTTP 404 until the first
     audio window is processed).
4. `GET /anger/history`
   - Provides the stored history (length controlled by `EAA_HISTORY`).
5. `GET /status`
   - Shows microphone status, detected samplerate and whether the streaming loop
     is running.
6. `POST /stream/stop`
   - Shuts down the background thread and microphone stream.
7. `WS /ws/anger`
   - Sends a JSON message each time a new score is available — ideal for live dashboards.

All streaming endpoints assume the server process can access the system
microphone. On macOS/Linux you may need to approve microphone permissions when
first launching the service.

## File-based Inference

Upload an audio clip (WAV/FLAC/MP3/OGG) up to 20 seconds long and receive an
anger score.

```bash
curl -X POST \
  -F "file=@sample.wav" \
  http://localhost:8000/infer/file
```

Response:

```json
{ "score": 5.72, "duration": 12.8 }
```

If the audio exceeds 20 seconds, is empty, or cannot be decoded you will get a
`400` response with a descriptive error message.

## Development Notes

- The repository is dependency-managed with `pyproject.toml` and `uv.lock`. Use
  `uv sync` or your preferred PEP 621-compatible tool.
- All inference utilities live in `src/eaa.py`. They are written to keep the
  model state on the same device across batch and streaming scenarios.
- We added `python3 -m compileall main.py src` to sanity check syntax; the test
  suite relies on ad-hoc manual exercises because the full model requires large
  checkpoints and microphone hardware.

## Troubleshooting

- **Model download fails:** ensure your HF credentials are available (`HF_TOKEN`) and
  the repositories named in the environment exist.
- **Microphone access denied:** check OS-level permissions; macOS requires granting
  terminal apps microphone access in System Settings.
- **High latency or dropouts:** adjust `EAA_BLOCK_SECONDS`, `EAA_WINDOW_SEC`, and
  `EAA_HOP_SEC`. Smaller block sizes reduce latency but increase CPU overhead.
- **CUDA out of memory:** run on CPU by forcing `CUDA_VISIBLE_DEVICES=""` or move to a
  machine with a larger GPU.

## License

MIT-License
