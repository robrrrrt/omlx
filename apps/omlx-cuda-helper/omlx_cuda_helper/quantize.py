# SPDX-License-Identifier: Apache-2.0
"""Standalone CUDA entry point for the shared oMLX oQh v2 writer."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import resource
import signal
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from omlx import __version__, oq
from omlx.oqh import format as fmt

from . import gpus, tensors

logger = logging.getLogger(__name__)


def _source_identity(source: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(
        p for p in source.iterdir() if p.is_file() and not p.name.startswith(".")
    ):
        logger.info("Verifying source file %s", path.name)
        digest.update(path.name.encode())
        digest.update(str(path.stat().st_size).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _write_record(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def run(args: argparse.Namespace) -> int:
    """Convert original weights using streamed calibration and the v2 writer."""
    if not mx.cuda.is_available():
        raise RuntimeError("Standalone quantization requires an MLX CUDA runtime")
    if not oq.HAS_MLX:
        raise RuntimeError("The oMLX quantization dependencies are not installed")
    source, output = args.source.resolve(), args.output.resolve()
    if not (source / "config.json").is_file():
        raise ValueError(f"No source config.json under {source}")
    if args.samples < 1 or args.sequence_length < 1:
        raise ValueError("Calibration samples and sequence length must be positive")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must not contain each other")
    record_path = output.parent / f".{output.name}.job.json"
    repository = Path(oq.__file__).resolve().parent.parent
    code_hash = hashlib.sha256()
    for root in (repository / "omlx", Path(__file__).parent):
        for path in sorted(root.rglob("*.py")):
            code_hash.update(str(path.relative_to(root)).encode())
            code_hash.update(path.read_bytes())
    identity = {
        "source": _source_identity(source),
        "level": args.level,
        "samples": args.samples,
        "sequence_length": args.sequence_length,
        "format_version": fmt.TRELLIS_VERSION,
        "writer_source_sha256": code_hash.hexdigest(),
        "text_only": getattr(args, "text_only", False),
        "preserve_mtp": getattr(args, "preserve_mtp", False),
    }
    hadamard = getattr(args, "precision", "oqh") == "oqh"
    if not hadamard:
        # oQe output is affine; there is no trellis format to pin.
        del identity["format_version"]
        identity["precision"] = "oqe"
    if args.resume:
        saved = json.loads(record_path.read_text())
        if saved["identity"] != identity:
            raise ValueError(
                "Source or quantization settings changed since this job started"
            )
        if output.is_dir() and not any(output.iterdir()):
            output.rmdir()
        if output.exists() and not hadamard:
            raise ValueError(
                "An interrupted oQe build cannot be resumed; delete its output "
                "and rerun with --resume to reuse the calibration cache"
            )
        if output.exists() and not fmt.is_unfinished_build(output):
            raise ValueError("Output is not an unfinished oQh build")
    elif output.exists() or record_path.exists():
        raise ValueError(
            "Output or job record exists; use --resume for an interrupted build"
        )
    else:
        saved = {"identity": identity, "attempts": []}
    tensors.check_backend()
    mx.set_cache_limit(1 << 30)
    args.imatrix_cache.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    revision = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    attempt = {
        "started_unix": time.time(),
        "omlx_version": __version__,
        "omlx_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "mlx_version": mx.__version__,
        "system": platform.platform(),
        "gpus": gpus.gpus(),
        "status": "running",
    }
    saved["attempts"].append(attempt)
    _write_record(record_path, saved)
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()

    def progress(phase, percent, detail="", meta=None):
        logger.info(
            "%s",
            json.dumps(
                {
                    "phase": phase,
                    "percent": percent,
                    "detail": detail,
                    "meta": meta or {},
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                    "gpu_active_bytes": mx.get_active_memory(),
                    "gpu_peak_bytes": mx.get_peak_memory(),
                    "host_peak_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss
                    * 1024,
                }
            ),
        )

    # Stream calibration where the sourcer knows the layout; elsewhere use
    # oMLX's own default (resident when the source fits in host memory).
    model_type = json.loads((source / "config.json").read_text()).get("model_type")
    trust_remote_code = getattr(args, "trust_remote_code", False)
    if trust_remote_code:
        # Remote tokenizer code may import xgrammar (Qwen4 does), which imports
        # torch; oMLX's stub stands in for torch exactly as on a Mac.
        from omlx._torch_stub import install as install_torch_stub

        install_torch_stub()
    stream = True if oq._stream_calibration_supported(model_type) else None
    try:
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            args.level,
            progress_callback=progress,
            text_only=getattr(args, "text_only", False),
            dtype="bfloat16",
            preserve_mtp=getattr(args, "preserve_mtp", False),
            auto_proxy_sensitivity=False,
            enhanced=True,
            hadamard=hadamard,
            stream_calibration=stream,
            imatrix_cache_path=str(args.imatrix_cache),
            imatrix_num_samples=args.samples,
            imatrix_seq_length=args.sequence_length,
            trust_remote_code=trust_remote_code,
        )
        version = fmt.checkpoint_version(output)
        if hadamard and version != fmt.TRELLIS_VERSION:
            raise RuntimeError("Conversion did not produce an oQh v2 checkpoint")
        if not hadamard and (
            version is not None
            or "quantization" not in json.loads((output / "config.json").read_text())
        ):
            raise RuntimeError("Conversion did not produce an affine oQe checkpoint")
        attempt["status"] = "complete"
    except KeyboardInterrupt:
        attempt["status"] = "interrupted"
        return 143 if interrupted else 130
    finally:
        signal.signal(signal.SIGTERM, previous)
        if attempt["status"] == "running":
            attempt["status"] = "failed"
        attempt["ended_unix"] = time.time()
        attempt["gpu_peak_bytes"] = mx.get_peak_memory()
        _write_record(record_path, saved)
    return 0
