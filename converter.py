"""Inspect GGUF models and automatically package trained PHOTON HierGen weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType
except ImportError:  # pragma: no cover - optional when gguf-py is not installed
    GGUFReader = GGUFWriter = GGMLQuantizationType = GGUFValueType = None

from gpu import add_arguments, arguments as gpu_arguments, require_gpu

FORMATS = {"inkling2_photon", "photon_hiergen"}
PORTABLE = "photon-hiergen-portable-v1"
DEFAULT_WORKER = Path(__file__).resolve().parent / ".build" / ("photon-core.exe" if os.name == "nt" else "photon-core")
IO_BUFFER_SIZE = 4 * 1024 * 1024  # 4 MiB streaming I/O buffer
_GGUF_MAGIC = b"GGUF"

_CACHE_LOCK = threading.Lock()
_FileIdentity = tuple[str, int, int, int, int, int]
_DIGEST_CACHE: dict[_FileIdentity, str] = {}
_METADATA_CACHE: dict[_FileIdentity, dict] = {}


def _require_gguf():
    if GGUFReader is None or GGUFWriter is None:
        raise ImportError("gguf package is required for GGUF inspection and conversion")


def _identity(resolved: Path, st: os.stat_result) -> _FileIdentity:
    return (str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _file_stat_key(path: Path) -> _FileIdentity:
    resolved = path.resolve()
    return _identity(resolved, resolved.stat())


def clear_digest_cache() -> None:
    """Clear cached file SHA-256 digests and sidecar metadata."""
    with _CACHE_LOCK:
        _DIGEST_CACHE.clear()
        _METADATA_CACHE.clear()


def get(reader, key):
    field = reader.get_field(key)
    if field is None:
        raise ValueError(f"GGUF metadata is missing {key}")
    return field.contents()


def digest(path, *, use_cache: bool = True, buffer_size: int = IO_BUFFER_SIZE) -> str:
    """Compute SHA-256 hex digest using chunked 4 MiB buffered streaming I/O.

    Caches digests in-process by resolved file identity and timestamps to avoid
    redundant full-file re-reads across inspect/convert/sidecar steps.
    """
    file_path = Path(path)
    cache_key = _file_stat_key(file_path) if use_cache else None
    if cache_key is not None:
        with _CACHE_LOCK:
            cached = _DIGEST_CACHE.get(cache_key)
            if cached is not None:
                return cached

    with file_path.open("rb", buffering=buffer_size) as stream:
        if cache_key is not None and _identity(Path(cache_key[0]), os.fstat(stream.fileno())) != cache_key:
            raise ValueError("GGUF changed while opening it for SHA-256 computation")
        if hasattr(hashlib, "file_digest"):
            hex_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:  # pragma: no cover - Python < 3.11 fallback
            hasher = hashlib.sha256()
            buf = bytearray(buffer_size)
            view = memoryview(buf)
            while True:
                n = stream.readinto(buf)
                if not n:
                    break
                hasher.update(view[:n])
            hex_digest = hasher.hexdigest()
        if cache_key is not None and (_identity(Path(cache_key[0]), os.fstat(stream.fileno())) != cache_key
                                      or _file_stat_key(file_path) != cache_key):
            raise ValueError("GGUF changed during SHA-256 computation")

    if cache_key is not None:
        with _CACHE_LOCK:
            _DIGEST_CACHE[cache_key] = hex_digest
    return hex_digest


def stream_copy_file(src, dst, *, buffer_size: int = IO_BUFFER_SIZE) -> int:
    """Copy a file using zero-copy os.sendfile when available, falling back to 4 MiB streaming I/O."""
    src_path = Path(src)
    dst_path = Path(dst)
    total_bytes = src_path.stat().st_size
    if total_bytes == 0:
        dst_path.write_bytes(b"")
        return 0

    sendfile = getattr(os, "sendfile", None)
    with src_path.open("rb", buffering=buffer_size) as fin, dst_path.open("wb", buffering=buffer_size) as fout:
        if sendfile is not None:
            try:
                in_fd = fin.fileno()
                out_fd = fout.fileno()
                offset = 0
                chunk = max(buffer_size, 64 * 1024 * 1024)
                while offset < total_bytes:
                    sent = sendfile(out_fd, in_fd, offset, min(chunk, total_bytes - offset))
                    if sent == 0:
                        break
                    offset += sent
                if offset == total_bytes:
                    return offset
                # Fall through to buffered copy for any remaining bytes.
                fin.seek(offset)
                fout.seek(offset)
            except OSError:
                fin.seek(0)
                fout.seek(0)

        buf = bytearray(buffer_size)
        view = memoryview(buf)
        copied = fin.tell()
        while True:
            n = fin.readinto(buf)
            if not n:
                break
            fout.write(view[:n])
            copied += n
        return copied


def is_gguf_file(path: Path) -> bool:
    """Quick 4-byte magic check to skip non-GGUF files without full mmap parsing."""
    try:
        with Path(path).open("rb") as stream:
            return stream.read(4) == _GGUF_MAGIC
    except OSError:
        return False


def validate_tensor_finiteness(array: np.ndarray, *, chunk_elems: int = 1024 * 1024) -> bool:
    """Cache-friendly chunked SIMD finiteness check with bounded temporary allocation and early exit."""
    flat = np.asarray(array).ravel()
    size = flat.size
    if size == 0:
        return True
    if size <= chunk_elems:
        return bool(np.isfinite(flat).all())
    for offset in range(0, size, chunk_elems):
        if not np.isfinite(flat[offset:offset + chunk_elems]).all():
            return False
    return True


def project_embeddings_batch(
    embeddings: np.ndarray,
    down_weight: np.ndarray,
    up_weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized NumPy BLAS two-stage projection for HierGen embedding batches."""
    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    w_down = np.ascontiguousarray(down_weight, dtype=np.float32)
    w_up = np.ascontiguousarray(up_weight, dtype=np.float32)
    projected = (x @ w_down) @ w_up
    if bias is not None:
        projected += np.asarray(bias, dtype=np.float32)
    return projected


def read_source(path):
    _require_gguf()
    try:
        return GGUFReader(path)
    except ValueError as error:
        if "is not a valid GGMLQuantizationType" not in str(error):
            raise
        raise ValueError(f"{error}. Install gguf-py from the llama.cpp source used to build the worker.") from error


def source_readers(path):
    reader = read_source(path)
    count = reader.get_field("split.count")
    if count is None or count.contents() == 1:
        return [reader]
    count = count.contents()
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name, re.IGNORECASE)
    if not match or not 2 <= count <= 99999 or int(match[3]) != count:
        raise ValueError("invalid split GGUF filename or shard count")
    readers = []
    for index in range(count):
        shard = path.with_name(f"{match[1]}-{index + 1:05d}-of-{count:05d}{path.suffix}")
        if not shard.is_file():
            raise ValueError(f"missing GGUF shard: {shard.name}")
        part = reader if shard == path else read_source(shard)
        if (get(part, "split.no") != index or get(part, "split.count") != count
                or part.endianess != reader.endianess):
            raise ValueError(f"inconsistent GGUF shard metadata: {shard.name}")
        readers.append(part)
    expected = get(readers[0], "split.tensors.count")
    names = [tensor.name for part in readers for tensor in part.tensors]
    if len(names) != expected or len(names) != len(set(names)):
        raise ValueError("split GGUF tensor count or names do not match the shard metadata")
    return readers


def inspect_readers(path, readers):
    architecture = get(readers[0], "general.architecture")
    tensors = {t.name: t for reader in readers for t in reader.tensors}
    embedding = tensors.get("token_embd.weight")
    role = ("photon_weights" if architecture in FORMATS else
            "embedding_schema_present" if embedding is not None else "unrecognized_embedding_schema")
    return {"path": str(path.resolve()), "architecture": architecture, "role": role,
            "embedding_shape": list(map(int, embedding.shape)) if embedding is not None else None,
            "tensor_count": len(tensors),
            "tensor_types": sorted({tensor.tensor_type.name for tensor in tensors.values()}),
            "shards": len(readers)}


def inspect(path):
    return inspect_readers(path, source_readers(path))


def merge_source(readers, path):
    _require_gguf()
    source = readers[0]
    writer = GGUFWriter(path, get(source, "general.architecture"), endianess=source.endianess)
    writer.data_alignment = source.alignment
    try:
        for field in source.fields.values():
            if (not field.types or field.name == "general.architecture"
                    or field.name.startswith(("split.", "GGUF."))):
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
        for part in readers:
            for tensor in part.tensors:
                writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                       tensor.n_bytes, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for part in readers:
            for tensor in part.tensors:
                writer.write_tensor_data(tensor.data, tensor_endianess=part.endianess)
    finally:
        writer.close()


def metadata(weights):
    _require_gguf()
    reader = GGUFReader(weights)
    architecture = get(reader, "general.architecture")
    if architecture not in FORMATS:
        raise ValueError(f"{weights} does not contain supported trained HierGen weights")
    source = get(reader, "photon.source_sha256")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        raise ValueError("invalid source GGUF fingerprint in PHOTON weights")
    info = {"source_sha256": source}
    for name in ("chunk_size", "prefix_tokens", "training_steps", "rank", "prompt_tail_tokens"):
        field = reader.get_field("photon." + name)
        if field is None and name == "prompt_tail_tokens":
            info[name] = 0
        elif field is None or field.types != [GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    for name, default in (("mtp_steps", 0), ("mtp_rank", info["rank"]), ("salience_heads", 1), ("nonlinear_mlp", 0)):
        field = reader.get_field("photon." + name)
        if field is None:
            info[name] = default
        elif field.types != [GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    return reader, info


def _cached_metadata_info(path: Path) -> dict:
    key = _file_stat_key(path)
    with _CACHE_LOCK:
        cached = _METADATA_CACHE.get(key)
        if cached is not None:
            return dict(cached)
    reader, info = metadata(path)
    del reader
    if _file_stat_key(path) != key:
        raise ValueError("GGUF changed during metadata reading")
    with _CACHE_LOCK:
        _METADATA_CACHE[key] = dict(info)
    return info


def find_sidecar(source, explicit, directories, required_mtp_steps=0, salience_heads=None, nonlinear_mlp=None, source_path=None):
    if explicit is not None:
        return explicit.resolve()
    base_path = Path(source_path).resolve() if source_path is not None else None
    matched = []
    for directory in sorted({p.resolve() for p in directories}):
        for path in sorted(directory.glob("*.gguf")):
            try:
                resolved = path.resolve(strict=True)
                if resolved == base_path or not resolved.is_file() or not is_gguf_file(resolved):
                    continue
                info = _cached_metadata_info(resolved)
            except (ValueError, OSError, TypeError, OverflowError, RuntimeError):
                continue
            if (info["source_sha256"] == source and info["mtp_steps"] == required_mtp_steps
                    and (salience_heads is None or info["salience_heads"] == salience_heads)
                    and (nonlinear_mlp is None or bool(info["nonlinear_mlp"]) == nonlinear_mlp)):
                matched.append((info["training_steps"], resolved))
    if not matched:
        return None
    newest = max(step for step, _ in matched)
    best = {path for step, path in matched if step == newest}
    if len(best) > 1:
        raise ValueError("multiple equally ranked weight files; select one with --sidecar")
    return next(iter(best))


def validate_weights(reader, info, width):
    _require_gguf()
    chunk, prefix, rank, tail = (info[k] for k in ("chunk_size", "prefix_tokens", "rank", "prompt_tail_tokens"))
    mtp_steps, mtp_rank = info.get("mtp_steps", 0), info.get("mtp_rank", rank)
    if not (4 <= chunk <= 2048 and chunk % 4 == 0 and 2 <= prefix <= 32 and 1 <= rank <= 256
            and 0 <= tail < chunk and info["training_steps"] > 0
            and 0 <= mtp_steps <= 4 and (mtp_steps == 0 or 1 <= mtp_rank <= 256)):
        raise ValueError("unsupported HierGen training dimensions")
    heads = info.get("salience_heads", 1)
    if not 1 <= heads <= 8 or width % heads or info.get("nonlinear_mlp", 0) not in (0, 1):
        raise ValueError("unsupported HierGen salience or nonlinear MLP metadata")
    shapes = {
        "chunk_weights": (chunk,), "chunk_down": (width * 4, rank), "chunk_up": (rank, width),
        "converter_down": (width, rank), "converter_up": (rank, width * prefix),
        "converter_gate": (width, prefix), "converter_bias": (width, prefix), "embedding_rms": (1,),
    }
    tensors = {t.name: t for t in reader.tensors}
    if "photon.salience" in tensors or heads > 1:
        shapes["salience"] = (width,) if heads == 1 else (width, heads)
    if mtp_steps > 0:
        shapes["mtp_down"] = (2 * width, mtp_rank)
        shapes["mtp_up"] = (mtp_rank, mtp_steps * width)
    for name, shape in shapes.items():
        tensor = tensors.get("photon." + name)
        if tensor is None or tuple(tensor.shape) != shape or tensor.tensor_type != GGMLQuantizationType.F32:
            raise ValueError(f"PHOTON tensor photon.{name} must be F32 with GGUF shape {shape}")
        if not validate_tensor_finiteness(tensor.data):
            raise ValueError(f"PHOTON tensor photon.{name} has non-finite values")
    weights = tensors["photon.chunk_weights"].data
    scale = tensors["photon.embedding_rms"].data.reshape(-1)[0]
    if (weights < 0).any() or abs(float(weights.sum(dtype=np.float64)) - 1.0) >= 1e-4 or scale <= 0:
        raise ValueError("invalid HierGen chunk weights or embedding scale")


def convert(args):
    if args.output.suffix.lower() != ".photon":
        raise ValueError("output path must end in .photon")
    if args.output.exists():
        raise FileExistsError(args.output)
    source_path = args.gguf.resolve()
    readers = source_readers(source_path)
    layout = inspect_readers(source_path, readers)
    if layout["role"] != "embedding_schema_present":
        raise ValueError(f"{layout['architecture']} needs a decoder adapter exposing token embeddings")
    if not args.sidecar and not args.sidecar_dir:
        args.sidecar_dir = [source_path.parent]
    if len(readers) == 1:
        del readers
        return convert_source(args, source_path, layout)
    with tempfile.TemporaryDirectory(prefix="photon-gguf-", dir=args.output.parent) as folder:
        merged = Path(folder) / "base.gguf"
        merge_source(readers, merged)
        del readers
        return convert_source(args, merged, layout)


SIDE_CAR_HALF_OPERATORS = frozenset(
    "photon." + name for name in ("chunk_down", "chunk_up", "converter_down", "converter_up", "mtp_down", "mtp_up")
)


def write_exact_half_sidecar(reader, path):
    """Encode operator matrices as F16 only if the F32 bits can be restored."""
    _require_gguf()
    writer = GGUFWriter(path, get(reader, "general.architecture"), endianess=reader.endianess)
    writer.data_alignment = reader.alignment
    try:
        for field in reader.fields.values():
            if (not field.types or field.name == "general.architecture"
                    or field.name.startswith(("split.", "GGUF."))):
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
        for t in reader.tensors:
            arr = t.data
            if t.name in SIDE_CAR_HALF_OPERATORS:
                if t.tensor_type != GGMLQuantizationType.F32:
                    raise ValueError(f"exact F16 packing requires an F32 input for {t.name}")
                # Check the actual IEEE representation, including signed zero.
                arr32 = np.asarray(arr, dtype=np.float32)
                with np.errstate(over="ignore", under="ignore"):
                    packed = arr32.astype(np.float16)
                if not np.array_equal(packed.astype(np.float32).view(np.uint32), arr32.view(np.uint32)):
                    raise ValueError(f"{t.name} cannot be stored as F16 without changing its values")
                writer.add_tensor(t.name, packed)
            else:
                writer.add_tensor(t.name, arr, raw_dtype=t.tensor_type, tensor_endianess=reader.endianess)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def has_explicit_calibration_options(args):
    return bool(getattr(args, "optimizer", None) is not None
                or getattr(args, "use_racing", False)
                or getattr(args, "spsa_steps", 0) or getattr(args, "coreset_size", None)
                or getattr(args, "tail_kl_weight", 1.0) != 1.0
                or getattr(args, "response_kl_weight", 1.0) != 1.0
                or getattr(args, "distill_loss", "kl") != "kl"
                or getattr(args, "reuse_response_log_softmax", False)
                or getattr(args, "stream_calibration_tokens", False)
                or getattr(args, "mtp_vocab_chunk_size", 0))


def convert_source(args, source_path, layout):
    from bundle import pack
    heads = getattr(args, "salience_heads", None)
    nonlinear = getattr(args, "nonlinear_mlp", None)
    exact_half_sidecar = getattr(args, "exact_f16_sidecar", False)
    # Auto-selection should not silently activate optional experimental formats.
    training_options = has_explicit_calibration_options(args)
    if getattr(args, "sidecar", None) is not None and training_options:
        raise ValueError("training options cannot be used with an existing --sidecar")

    def identify_inputs():
        source_hash = digest(source_path)
        sidecar = None if training_options else find_sidecar(
            source_hash, args.sidecar, args.sidecar_dir, getattr(args, "mtp_steps", 0),
            heads or 1, bool(nonlinear), source_path=getattr(args, "gguf", source_path),
        )
        return source_hash, sidecar

    command = [str(args.worker.resolve()), "check-portable", str(source_path)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if getattr(args, "parallel_compatibility_check", False):
        # Explicitly opt in: parallel model loading and hashing may contend on the same drive.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(subprocess.run, command, encoding="utf-8",
                                 capture_output=True, check=False, timeout=240,
                                 shell=False, env=env)
            source_hash, sidecar = identify_inputs()
            check = future.result()
    else:
        source_hash, sidecar = identify_inputs()
        check = subprocess.run(command, encoding="utf-8", capture_output=True, check=False,
                               timeout=240, shell=False, env=env)
    if check.returncode:
        errors = check.stderr.rstrip().splitlines()
        reason = next((line for line in reversed(errors) if "error loading model:" in line),
                      errors[-1] if errors else "native compatibility check failed")
        raise ValueError(reason)
    parity = json.loads(check.stdout)
    with tempfile.TemporaryDirectory() as temporary:
        calibration = None
        if sidecar is None:
            args.calibration_max_tokens = min(args.calibration_max_tokens, parity["context"])
            sidecar = Path(temporary) / "hierarchy.gguf"
            if args.train is None:
                args.train, args.validation = auto_corpus(
                    Path(temporary), args.chunk, args.calibration_max_tokens, args.worker, source_path)
            calibration = calibrate(args, source_path, source_hash, sidecar, parity)
        reader, info = metadata(sidecar)
        try:
            requested_mtp_steps = getattr(args, "mtp_steps", 0)
            if requested_mtp_steps and info["mtp_steps"] != requested_mtp_steps:
                raise ValueError("sidecar MTP steps do not match --mtp-steps")
            if heads is not None and info["salience_heads"] != heads:
                raise ValueError("sidecar salience heads do not match --salience-heads")
            if nonlinear is not None and bool(info["nonlinear_mlp"]) != nonlinear:
                raise ValueError("sidecar MLP does not match --nonlinear-mlp")
            if info["source_sha256"] != source_hash:
                raise ValueError("trained PHOTON weights do not match the source GGUF SHA-256")
            validate_weights(reader, info, layout["embedding_shape"][0])
            if exact_half_sidecar:
                # Bound conversion scratch space; existing FP32 path is unchanged.
                if sum(t.n_bytes for t in reader.tensors) > 64 * 1024 ** 2:
                    raise ValueError("exact F16 sidecar packing is limited to 64 MiB of input tensors")
                packed_sidecar = Path(temporary) / "hierarchy-f16-exact.gguf"
                write_exact_half_sidecar(reader, packed_sidecar)
                sidecar = packed_sidecar
            inkling_profile = (layout["architecture"] == "inkling2_loop"
                               and get(reader, "general.architecture") == "inkling2_photon")
        finally:
            del reader  # Windows cannot remove a calibration file while it is mapped.
        retrieval = args.retrieval_tokens if args.retrieval_tokens is not None else 32
        hierarchy = {k: v for k, v in info.items() if k not in ("rank", "mtp_rank") and (k != "mtp_steps" or v > 0)}
        if exact_half_sidecar:
            hierarchy["operator_storage"] = "f16_exact"
        hierarchy.update(weights=str(sidecar), retrieval_tokens=retrieval,
                         tool_context_tokens=768 if inkling_profile else 0,
                         active_turn_tokens=384 if inkling_profile else 0,
                         weights_sha256=digest(sidecar))
        manifest = {"format": PORTABLE, "source": parity["source"], "hierarchy": hierarchy,
                    "compatibility": {k: v for k, v in parity.items() if k != "source"}}
        if calibration:
            manifest["calibration"] = calibration
        print(pack(manifest, args.output))


def calibrate(args, source, source_hash, sidecar, parity):
    from calibration_data import TorchBackendUnavailable
    mtp_steps = getattr(args, "mtp_steps", 0)
    token_conditioned = parity.get("embedding_interface") == "token-conditioned"
    explicitly_torch = (getattr(args, "optimizer", None) is not None
                        or getattr(args, "tail_kl_weight", 1.0) != 1.0
                        or getattr(args, "response_kl_weight", 1.0) != 1.0
                        or getattr(args, "distill_loss", "kl") != "kl")
    if explicitly_torch and (token_conditioned or args.calibration_backend == "native"):
        raise ValueError("torch-only calibration options cannot be used with the native backend")
    extended = bool(getattr(args, "nonlinear_mlp", False) or (getattr(args, "salience_heads", None) or 1) > 1)
    if extended and (token_conditioned or args.calibration_backend == "native"):
        raise ValueError("--salience-heads > 1 and --nonlinear-mlp require the torch calibration backend")
    if mtp_steps > 0 and (token_conditioned or args.calibration_backend == "native"):
        raise ValueError("--mtp-steps requires the torch calibration backend")
    if token_conditioned and args.calibration_backend == "torch":
        raise ValueError("this model requires native calibration for its token-conditioned inputs")
    if not token_conditioned and args.calibration_backend != "native":
        try:
            from calibrate import train
            return train(args, source, source_hash, sidecar)
        except (ImportError, TorchBackendUnavailable):
            if args.calibration_backend == "torch" or mtp_steps > 0 or extended or explicitly_torch:
                raise
    from calibrate_native import train
    return train(args, source, source_hash, sidecar)


def auto_corpus(directory, chunk, maximum, worker, source):
    import random
    from calibration_data import TokenizerSession

    rng = random.Random(1778)
    codes = []
    while len(codes) < 12:
        code = rng.randrange(100, 1000)
        if code not in codes:
            codes.append(code)

    # Vary fact placement across start, middle, and late archive positions and
    # rotate short factual note, status log, and multi-detail record templates
    # so pooling weights and salience do not overfit to position 0 of one string.
    templates = (
        ("Note: the active package code is {code}.\n",
         "Item {i}: review complete.\n",
         "Question: What is the active package code?\nAnswer:\n"),
        ("Status log: build tag {code} verified.\n",
         "Log {i}: check passed ok.\n",
         "Question: Which build tag was verified?\nAnswer:\n"),
        ("Record: depot east, batch {code}, ready.\n",
         "Entry {i}: archive synced.\n",
         "Question: What is the ready batch number?\nAnswer:\n"),
    )

    if not 4 <= chunk <= 2048 or maximum <= chunk:
        raise ValueError("automatic calibration requires a chunk of 4–2048 tokens and room for its answer")
    low,high=0,chunk
    lines=chunk//5+2
    with TokenizerSession(worker,source) as tok_session:
        while low<=high:
            rows=[]
            for index,code in enumerate(codes):
                fact_fmt,filler_fmt,question=templates[(index+index//3)%len(templates)]
                slot=index%3
                if slot==0:
                    before=0
                elif slot==1:
                    before=lines//2
                else:
                    before=lines-(lines//4)
                head="".join(filler_fmt.format(i=i) for i in range(before))
                tail="".join(filler_fmt.format(i=i) for i in range(before,lines))
                rows.append({"prompt":head+fact_fmt.format(code=code)+tail+question,
                             "response":f"{code}.\n"})
            encoded=tok_session.encode(rows)
            if any(len(row["ids"])>maximum for row in encoded):
                high=lines-1
            elif any(row["prompt_tokens"]<chunk for row in encoded):
                low=lines+1
            else:
                break
            lines=(low+high)//2
        else:
            raise ValueError(f"automatic calibration examples cannot fit chunk {chunk} "
                             f"and token budget {maximum}; supply --train and --validation "
                             "or adjust the calibration dimensions")

    for split, batch in (("train", rows[:8]), ("validation", rows[8:])):
        payload = "".join(json.dumps(row) + "\n" for row in batch)
        (directory / (split + ".jsonl")).write_text(payload, encoding="utf-8")
    return directory / "train.jsonl", directory / "validation.jsonl"


def run(args):
    from bundle import resolve
    config = resolve(args.bundle, args.bundle_cache)
    with subprocess.Popen([str(args.worker.resolve()), "run-internal",
                           str(args.max_tokens), str(args.threads), args.device,
                           *gpu_arguments(args)],
                          stdin=subprocess.PIPE, encoding="utf-8", shell=False) as process:
        process.communicate(json.dumps(config, ensure_ascii=False) + "\n" + sys.stdin.read())
        return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("inspect", help="Read model information without allocating inference memory")
    view.add_argument("gguf", type=Path, metavar="GGUF_OR_PHOTON")
    view.add_argument("--verify-payloads", action="store_true",
                      help="for .photon input, verify complete payload hashes without extraction")
    make = commands.add_parser("convert", help="Convert a GGUF into a single .photon file")
    make.add_argument("gguf", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--sidecar", type=Path, help="Explicit hierarchy weights; selecting an MTP sidecar opts in to MTP")
    make.add_argument("--sidecar-dir", type=Path, action="append", default=[])
    make.add_argument("--exact-f16-sidecar", action="store_true",
                      help="pack exactly representable operator matrices from an explicit F32 sidecar as F16")
    make.add_argument("--retrieval-tokens", type=int, choices=range(65), metavar="0–64")
    make.add_argument("--train", type=Path)
    make.add_argument("--validation", type=Path)
    make.add_argument("--chunk", type=int, default=64)
    make.add_argument("--tail", type=int, default=16)
    make.add_argument("--prefix", type=int, default=4)
    make.add_argument("--rank", type=int, default=16)
    make.add_argument("--steps", type=int, default=8)
    make.add_argument("--lr", type=float, default=3e-4)
    make.add_argument("--calibration-device", default="cpu")
    make.add_argument("--calibration-backend", choices=("auto", "torch", "native"), default="auto")
    make.add_argument("--calibration-max-tokens", type=int, default=1024)
    make.add_argument("--stream-calibration-tokens", action="store_true",
                      help="use a single CPU tokenizer session with interleaved records for both splits")
    make.add_argument("--parallel-compatibility-check", action="store_true",
                      help="experimental overlap of native compatibility with file hashing")
    make.add_argument("--calibration-optimizer", dest="optimizer",
                      choices=("adamw", "muon", "soap", "ademamix", "fused-adamw"),
                      help="torch calibration only; default keeps ordinary AdamW")
    make.add_argument("--tail-kl-weight", type=float, default=1.0)
    make.add_argument("--response-kl-weight", type=float, default=1.0)
    make.add_argument("--distill-loss", choices=("kl", "shared_skew_kl"), default="kl",
                      help="optional same-trajectory skew loss for torch hierarchy calibration")
    make.add_argument("--skew-alpha", type=float, default=0.1)
    make.add_argument("--reuse-response-log-softmax", action="store_true",
                      help="reuse the response log probabilities for CE and KL in CPU torch calibration")
    make.add_argument("--native-racing", dest="use_racing", action="store_true",
                      help="opt in to experimental native calibration selection, with >=8 training examples")
    make.add_argument("--native-spsa-steps", dest="spsa_steps", type=int, default=0, choices=range(65),
                      metavar="0–64", help="opt in to native calibration bias search")
    make.add_argument("--native-coreset-size", dest="coreset_size", type=int, choices=range(1, 257),
                      metavar="1–256", help="opt in to native calibration coreset selection")

    make.add_argument("--salience-heads", type=int, choices=range(1, 9), metavar="1–8")
    make.add_argument("--nonlinear-mlp", action="store_true", default=None)
    make.add_argument("--mtp-steps", type=int, default=0, choices=range(5), metavar="0–4")
    make.add_argument("--mtp-vocab-chunk-size", type=int, default=0, metavar="0–4096",
                      help="CPU Torch MTP only: evaluate and differentiate the same loss in vocabulary tiles")
    start = commands.add_parser("run", help="Generate from stdin using a .photon file")
    start.add_argument("bundle", type=Path)
    start.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    start.add_argument("--device", choices=("cpu", "cuda", "gpu"), default="cpu")
    add_arguments(start)
    start.add_argument("--threads", type=int, default=4)
    start.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    try:
        if args.command == "run":
            require_gpu(parser, args)
        if args.command == "inspect":
            if args.gguf.suffix.lower() == ".photon":
                from bundle import inspect_bundle_file
                result = inspect_bundle_file(args.gguf, verify_payloads=args.verify_payloads)
            else:
                if args.verify_payloads:
                    parser.error("--verify-payloads is for an existing .photon container")
                result = inspect(args.gguf)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "convert":
            if args.exact_f16_sidecar and (args.sidecar is None or args.train is not None or args.validation is not None):
                parser.error("--exact-f16-sidecar requires explicit --sidecar and no calibration inputs")
            if bool(args.train) != bool(args.validation):
                parser.error("--train and --validation must be supplied together")
            if (args.use_racing or args.spsa_steps or args.coreset_size) and args.calibration_backend != "native":
                parser.error("native experiments require --calibration-backend native")
            if not 0.0 <= args.skew_alpha < 1.0:
                parser.error("--skew-alpha must be finite and in [0, 1)")
            if args.reuse_response_log_softmax and (args.calibration_backend != "torch"
                    or args.calibration_device != "cpu" or args.distill_loss != "kl"):
                parser.error("--reuse-response-log-softmax requires CPU torch standard KL calibration")
            if args.distill_loss == "kl" and args.skew_alpha != 0.1:
                parser.error("--skew-alpha requires --distill-loss shared_skew_kl")
            if not 0 <= args.mtp_vocab_chunk_size <= 4096:
                parser.error("--mtp-vocab-chunk-size must be between 0 and 4096")
            if args.mtp_vocab_chunk_size and (not args.mtp_steps or args.calibration_device != "cpu"
                                                or args.calibration_backend == "native"):
                parser.error("--mtp-vocab-chunk-size requires CPU Torch calibration with --mtp-steps")
            if args.distill_loss != "kl" and (args.calibration_backend == "native" or args.mtp_steps > 0):
                parser.error("shared skew KL is supported only in torch non-MTP calibration")
            if args.sidecar and has_explicit_calibration_options(args):
                parser.error("training options cannot be used with an existing --sidecar")
            convert(args)
        else:
            return run(args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, subprocess.TimeoutExpired) as error:
        print(f"photon-converter: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
