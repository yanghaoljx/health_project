"""Offline, optional Qwen3-Embedding-4B document encoder for local S-MAC.

The caller supplies a single de-identified report without age, identifiers
or dates. No historical text assembly is implied. For exact reproduction
of a study visit, supply its archived embedding directly to Engine.predict.
"""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

MAX_CHARS = 4096
MAX_TOKENS = 1024
IDLE_SECONDS = 60
TIMEOUT_SECONDS = 180

_directory = os.getenv("SMAC_QWEN_DIR")
SNAPSHOT = Path(_directory).expanduser().resolve() if _directory else None
_lock = threading.Lock()
_process = None
_idle = None


def available() -> bool:
    """Require a trusted local Qwen3-Embedding-4B directory, never fetch it."""
    if SNAPSHOT is None or not SNAPSHOT.is_dir():
        return False
    required = ("config.json", "tokenizer.json", "tokenizer_config.json")
    return (all((SNAPSHOT / name).is_file() for name in required)
            and any(SNAPSHOT.glob("*.safetensors")))


def _stop():
    global _process, _idle
    if _idle is not None:
        _idle.cancel()
        _idle = None
    if _process is not None:
        proc, _process = _process, None
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def close():
    """Release the optional model and its private pipes."""
    with _lock:
        _stop()


def _unload():
    with _lock:
        if threading.current_thread() is _idle:
            _stop()


def _start():
    # Keep the optional model outside the main process so all memory, including
    # framework buffers, is returned to the OS after 60 s idle. No network access.
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
               TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0', USE_TORCH='1',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
    return subprocess.Popen(
        [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
    )


def encode(text: str) -> list[float]:
    """Return one unit-length 2,560-D vector. Never truncate or silently switch models."""
    global _process, _idle
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a de-identified examination report.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Limit each report to {MAX_CHARS:,} characters.")
    if not available():
        raise RuntimeError("The local Qwen3-Embedding-4B weights are unavailable.")
    if not _lock.acquire(timeout=20):
        raise RuntimeError("The local report encoder is busy. Please retry shortly.")
    try:
        if _idle is not None:
            _idle.cancel()
            _idle = None
        if _process is None or _process.poll() is not None:
            _stop()
            _process = _start()
        watchdog = threading.Timer(TIMEOUT_SECONDS, _process.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            # One JSON line per report. No report contents in logs, argv or files.
            _process.stdin.write((json.dumps(text) + "\n").encode("ascii"))
            _process.stdin.flush()
            answer = json.loads(_process.stdout.readline())
        finally:
            watchdog.cancel()
    except (ValueError, OSError):
        _stop()
        raise RuntimeError("Local report encoding failed. Check the local model and memory.") from None
    finally:
        if _process is not None:
            _idle = threading.Timer(IDLE_SECONDS, _unload)
            _idle.daemon = True
            _idle.start()
        _lock.release()
    if answer == "length":
        raise ValueError(f"Report exceeds the {MAX_TOKENS:,}-token local limit. No text was truncated.")
    if (not isinstance(answer, list) or len(answer) != 2560
            or not math.isclose(math.hypot(*answer), 1.0, abs_tol=1e-5)):
        raise RuntimeError("The local report encoder did not return a valid vector.")
    return answer


def _serve():
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.set_num_threads(4)
    assert SNAPSHOT is not None
    tokenizer = AutoTokenizer.from_pretrained(
        SNAPSHOT, padding_side='left', local_files_only=True, trust_remote_code=False)
    model = None

    def run(document):
        nonlocal model
        # Follow the model card for *documents*, which have no query prompt.
        batch = tokenizer(document, return_tensors="pt", truncation=False)
        if batch.input_ids.shape[1] > MAX_TOKENS:
            return "length"
        if model is None:
            model = AutoModel.from_pretrained(
                SNAPSHOT, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                torch_dtype=torch.float32, low_cpu_mem_usage=True
            ).cpu().eval()
        with torch.inference_mode():
            # One unpadded document. The last position is the last non-padding token.
            output = model(**batch, use_cache=False).last_hidden_state[:, -1, :]
            unit = torch.nn.functional.normalize(output.float(), p=2, dim=1)
            return unit[0].tolist()

    for line in sys.stdin.buffer:
        result = run(json.loads(line))
        del line
        print(json.dumps(result, allow_nan=False), flush=True)
        del result


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _serve()
else:
    atexit.register(close)
