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


def _oqe_args(tmp_path, **overrides):
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    (source / "config.json").write_text('{"model_type": "flint"}')
    (source / "model.safetensors").write_bytes(b"weights")
    values = dict(
        source=source,
        output=tmp_path / "output",
        imatrix_cache=tmp_path / "cache" / "imatrix.npz",
        level=6,
        samples=128,
        sequence_length=512,
        resume=False,
        precision="oqe",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _cuda(monkeypatch):
    monkeypatch.setattr(quantize.mx.cuda, "is_available", lambda: True)
    monkeypatch.setattr(quantize.oq, "HAS_MLX", True)
    monkeypatch.setattr(quantize.tensors, "check_backend", lambda: None)
    monkeypatch.setattr(quantize.gpus, "gpus", lambda: [])


def test_oqe_precision_builds_affine_and_records_identity(tmp_path, monkeypatch):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path)
    seen = {}

    def convert(source, output, level, **kwargs):
        seen.update(kwargs, level=level)
        os.makedirs(output)
        with open(os.path.join(output, "config.json"), "w") as f:
            json.dump({"quantization": {"bits": 6, "group_size": 64}}, f)

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    assert quantize.run(args) == 0
    assert seen["hadamard"] is False and seen["enhanced"] is True
    assert seen["level"] == 6
    saved = json.loads((tmp_path / ".output.job.json").read_text())
    assert saved["identity"]["precision"] == "oqe"
    assert "format_version" not in saved["identity"]
    assert saved["attempts"][-1]["status"] == "complete"


def test_oqe_rejects_trellis_output_and_partial_resume(tmp_path, monkeypatch):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path)

    def convert(source, output, level, **kwargs):
        os.makedirs(output)
        with open(os.path.join(output, "config.json"), "w") as f:
            json.dump({"quantization": {}, quantize.fmt.CONFIG_KEY: {"version": 2}}, f)

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    with pytest.raises(RuntimeError, match="affine oQe"):
        quantize.run(args)
    args.resume = True
    with pytest.raises(ValueError, match="cannot be resumed"):
        quantize.run(args)


def test_default_precision_keeps_oqh_identity(tmp_path, monkeypatch):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path)
    del args.precision
    seen = {}

    def convert(source, output, level, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    with pytest.raises(RuntimeError, match="stop"):
        quantize.run(args)
    saved = json.loads((tmp_path / ".output.job.json").read_text())
    assert seen["hadamard"] is True
    assert "precision" not in saved["identity"]
    assert saved["identity"]["format_version"] == quantize.fmt.TRELLIS_VERSION


@pytest.mark.parametrize(
    ("model_type", "expected"), [("flint", True), ("inkling2_loop", None)]
)
def test_streams_calibration_only_for_supported_layouts(
    tmp_path, monkeypatch, model_type, expected
):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path)
    (args.source / "config.json").write_text(json.dumps({"model_type": model_type}))
    seen = {}

    def convert(source, output, level, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    with pytest.raises(RuntimeError, match="stop"):
        quantize.run(args)
    assert seen["stream_calibration"] is expected


@pytest.mark.parametrize("trust", [False, True])
def test_trust_remote_code_is_forwarded_and_off_by_default(
    tmp_path, monkeypatch, trust
):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path)
    if trust:
        args.trust_remote_code = True
    seen = {}

    def convert(source, output, level, **kwargs):
        seen.update(kwargs)
        os.makedirs(output)
        with open(os.path.join(output, "config.json"), "w") as f:
            json.dump({"quantization": {"bits": 6, "group_size": 64}}, f)

    stub = []
    monkeypatch.setattr("omlx._torch_stub.install", lambda: stub.append(1))
    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    assert quantize.run(args) == 0
    assert seen["trust_remote_code"] is trust
    assert stub == ([1] if trust else [])


@pytest.mark.parametrize("flags", [{}, {"text_only": True}, {"preserve_mtp": True}])
def test_text_only_and_mtp_follow_omlx_defaults(tmp_path, monkeypatch, flags):
    _cuda(monkeypatch)
    args = _oqe_args(tmp_path, **flags)
    seen = {}

    def convert(source, output, level, **kwargs):
        seen.update(kwargs)
        os.makedirs(output)
        with open(os.path.join(output, "config.json"), "w") as f:
            json.dump({"quantization": {"bits": 6, "group_size": 64}}, f)

    monkeypatch.setattr(quantize.oq, "quantize_oq_streaming", convert)
    assert quantize.run(args) == 0
    assert seen["text_only"] is flags.get("text_only", False)
    assert seen["preserve_mtp"] is flags.get("preserve_mtp", False)
    saved = json.loads((tmp_path / ".output.job.json").read_text())
    assert saved["identity"]["text_only"] is flags.get("text_only", False)
    assert saved["identity"]["preserve_mtp"] is flags.get("preserve_mtp", False)
