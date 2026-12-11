# SPDX-License-Identifier: Apache-2.0
"""Job identity and recovery for standalone quantization."""

import argparse
import json
import os

import pytest
from omlx_cuda_helper import quantize


def test_resume_after_calibration_interruption_checks_identity(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "flint"}')
    weights = source / "model.safetensors"
    weights.write_bytes(b"weights-v1")
    args = argparse.Namespace(
        source=source,
        output=tmp_path / "output",
        imatrix_cache=tmp_path / "cache" / "imatrix.safetensors",
        level=2,
        samples=128,
        sequence_length=512,
        resume=False,
    )
    monkeypatch.setattr(quantize.mx.cuda, "is_available", lambda: True)
    monkeypatch.setattr(quantize.oq, "HAS_MLX", True)
    monkeypatch.setattr(quantize.tensors, "check_backend", lambda: None)
    monkeypatch.setattr(quantize.gpus, "gpus", lambda: [])
    calls = []

    def interrupted(source, output, level, **kwargs):
        assert not args.output.exists()
        args.output.mkdir()
        calls.append(level)
        raise RuntimeError("interrupted calibration")

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", interrupted)
    with pytest.raises(RuntimeError, match="interrupted calibration"):
        quantize.run(args)
    args.resume = True
    os.utime(weights, (1, 1))
    with pytest.raises(RuntimeError, match="interrupted calibration"):
        quantize.run(args)
    saved = json.loads((tmp_path / ".output.job.json").read_text())
    assert calls == [2, 2]
    assert [attempt["status"] for attempt in saved["attempts"]] == ["failed", "failed"]
    args.level = 6
    with pytest.raises(ValueError, match="settings changed"):
        quantize.run(args)
    args.level = 2
    weights.write_bytes(b"weights-v2")
    os.utime(weights, (1, 1))
    with pytest.raises(ValueError, match="Source"):
        quantize.run(args)
    assert calls == [2, 2]
