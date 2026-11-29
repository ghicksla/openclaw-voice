"""CPU transcription stays on the fast path, and a long wait does not look finished."""

from pathlib import Path

import numpy as np

from src.server.stt import SAMPLE_RATE_HZ, WhisperSTT

MAIN_PY = Path(__file__).resolve().parents[1] / "src" / "server" / "main.py"


def test_cpu_final_pass_is_fast_and_skips_denoise_on_short_clips():
    engine = WhisperSTT.__new__(WhisperSTT)
    engine.device = "cpu"
    short = np.zeros(int(4.0 * SAMPLE_RATE_HZ), dtype=np.float32)
    long = np.zeros(int(12.0 * SAMPLE_RATE_HZ), dtype=np.float32)
    assert engine._final_pass_settings(short) == (1, False, False)
    assert engine._final_pass_settings(long) == (1, True, False)

    engine.device = "cuda"
    assert engine._final_pass_settings(short) == (5, True, True)


def test_standby_handoff_keeps_the_client_working():
    source = MAIN_PY.read_text()
    marker = "Foreground voice turn handed off to background delivery."
    handoff = source.split(marker)[0].rsplit("except asyncio.TimeoutError:", 1)[-1]
    assert "background_task_started" in handoff
    assert '"type": "response_complete"' not in handoff
    assert '"state": "idle"' not in handoff
