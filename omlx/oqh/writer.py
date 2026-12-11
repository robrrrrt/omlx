"""The oQh pass of an oQ build.

The main oQ pass writes every tensor except the oQh targets. This pass walks
the original model layer by layer like the oQe refinement, collects each
target's input Gram and writes every target in oQh format version 2 (see
``omlx.oqh.trellis``) into new shards, as trellis codes from ``quantize`` at the
code ``targets.trellis_plan`` gave it. The other affine tensors the walk sees
get the usual oQe code refinement.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from .. import oq
from . import quantize, targets

_MIN_TILES = 16384
_HELPER_MIN_TILES = 65536
_PARTS = ("tq_words", "tq_rscale", "tq_isign", "tq_osign")
_FACTOR_AHEAD = ThreadPoolExecutor(1, thread_name_prefix="oqh-factor")


def _complete_header(path) -> dict | None:
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        try:
            header = json.loads(f.read(size))
        except ValueError:
            return None
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    if 8 + size + max(ends, default=0) != path.stat().st_size:
        return None
    return header


def _float_weight(module) -> mx.array:
    """The module's weight as floats, dequantizing a quantized calibration source."""
    w = module.weight
    if mx.issubdtype(w.dtype, mx.floating):
        return w
    return mx.dequantize(
        w,
        module.scales,
        getattr(module, "biases", None),
        group_size=module.group_size,
        bits=module.bits,
        mode=getattr(module, "mode", "affine"),
    )


class OqhWriter:
    """Writes oQh targets; the other refinable tensors go to the oQe refine writer.

    progress(done, total) is called with trellis tiles after each search step.
    """

    def __init__(
        self,
        refine,
        plan: dict,
        shapes: dict,
        scheme,
        shard_index,
        progress,
        search=None,
        resume=False,
    ):
        self.refine = refine
        self.scheme = scheme
        self.output = refine.output
        self.weight_map = refine.weight_map
        self.specs = plan["tensors"]
        self.shapes = shapes
        self.shard_index = shard_index
        self.progress = progress
        self.entries: dict[str, dict] = {}
        self.done: set[str] = set()
        self.engine = quantize.Engine(search)
        self._min_tiles = _MIN_TILES if search is None else _HELPER_MIN_TILES
        self.total_tiles = sum(math.prod(shapes[p]) // 256 for p in self.specs)
        self._out: dict[str, mx.array] = {}
        self._parts: dict[str, dict[int, dict]] = {}
        self._resume = resume
        # CPU factorization outlasts the CUDA search (pip OpenBLAS); on Metal it does not.
        self._ahead = mx.cuda.is_available()
        self._range_root = (
            self.output / ".oqh-ranges" if self.output is not None else None
        )
        if resume:
            self._reuse_finished()

    def _units(self) -> dict[str, list[str]]:
        units: dict[str, list[str]] = {}
        for key in self.specs:
            routed = targets.expert_projection(key)
            base, proj = key.rsplit(".", 1)
            if routed is not None:
                fused = "down_proj" if routed[1] == "down" else "gate_up_proj"
                path = f"{routed[0]}.{fused}"
            elif base.endswith(".shared_expert") and proj != "down_proj":
                path = f"{base}.gate_up_proj"
            else:
                path = key
            units.setdefault(path, []).append(key)
        return units

    def _reuse_finished(self) -> None:
        units = self._units()
        first = self.shard_index
        for shard in sorted(self.output.glob("model-*-of-PLACEHOLDER.safetensors")):
            index = int(shard.name.split("-")[1])
            if index <= first:
                continue
            header = _complete_header(shard) or {}
            dropped = sorted(
                k.removesuffix(".tq_words")
                for k in header
                if k.endswith(".tq_words") and k.removesuffix(".tq_words") not in units
            )
            if dropped:
                raise RuntimeError(
                    f"oQh resume: {shard.name} holds {dropped[0]}, which the plan "
                    f"no longer encodes; remove {self.output} and build again"
                )
            finished = [
                (path, members)
                for path, members in units.items()
                if all(f"{path}.{part}" in header for part in _PARTS)
            ]
            if not finished:
                shard.unlink()
                continue
            self.shard_index = max(self.shard_index, index)
            for path, members in finished:
                code = self.specs[members[0]]["code"]
                words = header[f"{path}.tq_words"]["shape"]
                signs = header[f"{path}.tq_isign"]["shape"]
                sets = words[0] if len(signs) == 3 else 1
                if words[-1] != targets._TRELLIS_RATE[code] * math.prod(signs) // sets:
                    raise RuntimeError(
                        f"oQh resume: {path} in {shard.name} is not {code}; "
                        f"the plan changed, remove {self.output} and build again"
                    )
                for part in _PARTS:
                    self.weight_map[f"{path}.{part}"] = shard.name
                self.entries[path] = {"code": code}
                self.done.update(members)
        self.total_tiles -= sum(math.prod(self.shapes[k]) // 256 for k in self.done)

    def _emit(self, path, code, experts, shared_isign, total, first, tensors):
        if experts and self._range_root is not None:
            directory = self._range_root / hashlib.sha256(path.encode()).hexdigest()
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{first:06d}.safetensors"
            temporary = directory / f".{first:06d}.pending.safetensors"
            mx.save_safetensors(
                str(temporary),
                {name: mx.array(value) for name, value in tensors.items()},
                metadata={"path": path, "code": code, "total": str(total)},
            )
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            temporary.replace(destination)
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        self._merge(path, code, experts, shared_isign, total, first, tensors)

    def _merge(self, path, code, experts, shared_isign, total, first, tensors):
        parts = self._parts.setdefault(path, {})
        parts[first] = tensors
        if sum(len(t["tq_words"]) for t in parts.values()) < total:
            return
        ranges = [parts[f] for f in sorted(parts)]
        del self._parts[path]
        joined = {
            name: np.concatenate([t[name] for t in ranges])
            for name in ("tq_words", "tq_rscale", "tq_osign")
        }
        joined["tq_isign"] = ranges[0]["tq_isign"]
        if not experts:
            for name in ("tq_words", "tq_rscale", "tq_osign"):
                joined[name] = joined[name][0]
        elif not shared_isign:
            joined["tq_isign"] = np.stack([joined["tq_isign"]] * total)
        for name, value in joined.items():
            self._out[f"{path}.{name}"] = mx.array(value)
        self.entries[path] = {"code": code}

    def _start(
        self,
        path,
        w,
        grams,
        key_path,
        factors,
        experts,
        shared_isign=True,
        span=None,
    ):
        code = self.specs[key_path]["code"]
        n_exp, n, k = w.shape
        first, total = span or (0, n_exp)
        key = self.scheme.rotation(key_path, k)[0]
        ineg = quantize.negative_signs(key, k)
        if key not in factors:
            factors[key] = quantize.factor(grams.reshape(-1, k, k), ineg)
        oneg = np.stack(
            [
                quantize.negative_signs(f"{path}.{e}", n)
                for e in range(first, first + n_exp)
            ]
        )
        done = functools.partial(
            self._emit, path, code, experts, shared_isign, total, first
        )
        self.engine.jobs.append(quantize.Job(code, w, ineg, oneg, factors[key], done))

    def _dense(self, gram, items) -> None:
        factors = {}
        shared = {}
        for name, module in items:
            w = _float_weight(module)
            self.done.add(name)
            base, proj = name.rsplit(".", 1)
            if base.endswith(".shared_expert") and proj != "down_proj":
                shared.setdefault(base, {})[proj] = (name, w)
                continue
            self._start(name, w[None], gram, name, factors, experts=False)
        for base, parts in shared.items():
            (gate, wg), (_, wu) = parts["gate_proj"], parts["up_proj"]
            w = mx.concatenate([wg, wu])[None]
            self._start(f"{base}.gate_up_proj", w, gram, gate, factors, experts=False)

    def _experts(self, collector, owner, items) -> None:
        by = {targets.expert_projection(n)[1]: (n, m) for n, m in items}
        n_exp = int(items[0][1].weight.shape[0])
        self.done.update(n for n, _ in items)
        jobs = []
        if "gate" in by:
            (gate, gm), (_, um) = by["gate"], by["up"]
            base = targets.expert_projection(gate)[0]

            def weights(a, b, gm=gm, um=um):
                return mx.concatenate(
                    [oq._float_experts(gm, a, b), oq._float_experts(um, a, b)], 1
                )

            n, k = self.shapes[gate][-2:]
            jobs.append((f"{base}.gate_up_proj", gate, weights, True, 2 * n, k))
        if "gate_up" in by:
            gate_up, gum = by["gate_up"]
            base = targets.expert_projection(gate_up)[0]

            def weights(a, b, gum=gum):
                w = oq._float_experts(gum, a, b)
                if self.scheme.interleaved_gate_up:
                    w = mx.concatenate([w[:, 0::2], w[:, 1::2]], 1)
                return w

            n, k = self.shapes[gate_up][-2:]
            jobs.append((f"{base}.gate_up_proj", gate_up, weights, True, n, k))
        if "down" in by:
            down, dm = by["down"]
            base = targets.expert_projection(down)[0]
            jobs.append(
                (
                    f"{base}.down_proj",
                    down,
                    functools.partial(oq._float_experts, dm),
                    False,
                    *self.shapes[down][-2:],
                )
            )
        work = []
        for path, key_path, weights, shared_isign, n, k in jobs:
            restored = []
            saved_ranges = ()
            if self._resume and self._range_root is not None:
                directory = self._range_root / hashlib.sha256(path.encode()).hexdigest()
                saved_ranges = sorted(directory.glob("[0-9]*.safetensors"))
            for saved in saved_ranges:
                header = _complete_header(saved)
                if header is None:
                    raise ValueError(f"Incomplete oQh range checkpoint: {saved}")
                metadata = header["__metadata__"]
                code = self.specs[key_path]["code"]
                if metadata != {"path": path, "code": code, "total": str(n_exp)}:
                    raise ValueError(
                        f"oQh range checkpoint differs from the plan: {saved}"
                    )
                first = int(saved.stem)
                count = header["tq_words"]["shape"][0]
                rot_in = quantize.rot_in_for(k)
                expected = {
                    "tq_words": (
                        [count, n, int(k * targets._TRELLIS_RATE[code] / 32)],
                        "U32",
                    ),
                    "tq_rscale": ([count, n], "F32"),
                    "tq_isign": ([k // rot_in, rot_in // 32], "U32"),
                    "tq_osign": (
                        [count, n // quantize.ROT_OUT, quantize.ROT_OUT // 32],
                        "U32",
                    ),
                }
                if count < 1 or any(
                    header[name]["shape"] != shape or header[name]["dtype"] != dtype
                    for name, (shape, dtype) in expected.items()
                ):
                    raise ValueError(
                        f"oQh range checkpoint has incompatible tensors: {saved}"
                    )
                stop = first + count
                if first < 0 or stop > n_exp or (restored and first < restored[-1][1]):
                    raise ValueError(
                        f"Overlapping or out-of-range oQh checkpoint: {saved}"
                    )
                restored.append((first, stop))
                tensors = {
                    name: np.array(value) for name, value in mx.load(str(saved)).items()
                }
                self._merge(path, code, True, shared_isign, n_exp, first, tensors)
                self.total_tiles -= (stop - first) * n * k // 256
            remaining = []
            for begin, end in collector.expert_ranges(
                owner, n_exp, k, n, ahead=self._ahead
            ):
                cursor = begin
                for first, stop in restored:
                    if stop <= cursor or first >= end:
                        continue
                    if cursor < first:
                        remaining.append((cursor, first))
                    cursor = min(end, stop)
                if cursor < end:
                    remaining.append((cursor, end))
            work += [(path, key_path, weights, shared_isign, k, a, b) for a, b in remaining]
        pending = self._factor_ahead(collector, owner, work, 0)
        for index, (path, key_path, weights, shared_isign, k, a, b) in enumerate(work):
            grams, factors = None, {}
            if self._ahead:
                u, ub, dead = pending.result()
                key = self.scheme.rotation(key_path, k)[0]
                factors[key] = (mx.array(u), mx.array(ub), dead)
                del u, ub
                pending = self._factor_ahead(collector, owner, work, index + 1)
            else:
                grams = collector.switch_gram(owner, a, b)
            self._start(
                path,
                weights(a, b),
                grams,
                key_path,
                factors,
                experts=True,
                shared_isign=shared_isign,
                span=(a, n_exp),
            )
            self._step_while(1)

    def _factor_ahead(self, collector, owner, work, index):
        """Factor ``work[index]`` on a CPU thread while the GPU searches the current range."""
        if not self._ahead or index == len(work):
            return None
        _, key_path, _, _, k, a, b = work[index]
        key = self.scheme.rotation(key_path, k)[0]
        grams = collector.switch_gram(owner, a, b).reshape(-1, k, k)
        g = quantize.rotated_grams(grams, quantize.negative_signs(key, k))
        return _FACTOR_AHEAD.submit(quantize.factor_rotated, g)

    def _step_while(self, min_tiles: int) -> None:
        while self.engine.jobs and self.engine.pending_tiles() >= min_tiles:
            self.engine.step()
            self.progress(self.engine.tiles_done, self.total_tiles)

    def process(self, collector, modules: dict, stats: dict) -> None:
        mine = {n: m for n, m in modules.items() if n in self.specs}
        rest = {n: m for n, m in modules.items() if n not in self.specs}
        owners: dict[str, list] = {}
        for name, module in mine.items():
            owners.setdefault(collector.aliases.get(name, name), []).append(
                (name, module)
            )
        for owner, items in owners.items():
            items = [(n, m) for n, m in items if n not in self.done]
            if not items:
                collector.switch_rows.pop(owner, None)
                continue
            if owner in collector.grams:
                self._dense(collector.grams[owner], items)
            elif owner in collector.switch_rows:
                self._experts(collector, owner, items)
                collector.switch_rows.pop(owner)
            mx.clear_cache()
        stats["oqh_tensors"] = len(self.done)
        oq._refine_captured(collector, rest, self, stats)
        self._step_while(self._min_tiles)
        mx.clear_cache()

    def spec(self, base: str):
        return self.refine.spec(base)

    def read(self, base: str):
        return self.refine.read(base)

    def write(self, base: str, packed) -> None:
        self.refine.write(base, packed)

    def layer_done(self, layer_idx: int) -> None:
        self.refine.layer_done(layer_idx)
        if sum(v.nbytes for v in self._out.values()) >= oq._MAX_SHARD_BYTES:
            self._flush_oqh()

    def _flush_oqh(self) -> None:
        if not self._out:
            return
        self.shard_index += 1
        shard = f"model-{self.shard_index:05d}-of-PLACEHOLDER.safetensors"
        mx.save_safetensors(
            str(self.output / shard), self._out, metadata={"format": "mlx"}
        )
        for key in self._out:
            self.weight_map[key] = shard
        self._out = {}
        mx.clear_cache()

    def finish(self) -> None:
        missing = sorted(set(self.specs) - self.done)
        if missing:
            raise RuntimeError(
                f"oQh: {len(missing)} tensors got no calibration input, "
                f"first: {missing[:3]}"
            )
        self._step_while(1)
        self.refine.finish()
        self._flush_oqh()
        if self._range_root is not None and self._range_root.exists():
            shutil.rmtree(self._range_root)
