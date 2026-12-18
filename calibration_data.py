"""Shared input and sidecar I/O for PHOTON calibrators."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from bundle import publish_new_file
from gguf import GGUFWriter
import numpy as np


class TorchBackendUnavailable(ValueError):
    """The installed Transformers backend cannot load the frozen GGUF."""


def examples(file):
    rows = []
    with file.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, start=1):
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{file}:{n}: invalid JSON") from error
            if not isinstance(example, dict) or not all(
                    isinstance(example.get(k), str) and example[k] for k in ("prompt", "response")):
                raise ValueError(f"{file}:{n} requires nonempty prompt and response strings")
            rows.append({key: example[key] for key in ("prompt", "response")})
    if not rows:
        raise ValueError(f"{file} contains no examples")
    return rows


class TokenizerSession:
    """Persistent `tokenize-portable` worker that avoids reloading GGUF vocab per batch."""

    def __init__(self, worker, source):
        self.worker = Path(worker).resolve()
        self.source = str(source)
        self._proc = None
        self._stderr = None

    def __enter__(self):
        # Keep diagnostic output off the pipe. Loading a large GGUF can emit
        # enough metadata to fill a pipe before the first response is read.
        self._stderr = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        try:
            self._open()
        except BaseException:
            self._stderr.close()
            self._stderr = None
            raise
        return self

    def _open(self):
        self._proc = subprocess.Popen(
            [str(self.worker), "tokenize-portable", self.source],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            encoding="utf-8",
            bufsize=1,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )

    def _failure(self):
        # Read at most 8 KiB from the end of this invocation's private log.
        if self._proc.poll() is None:
            return ValueError("tokenizer returned an incomplete calibration batch")
        with open(self._stderr.fileno(), "rb", closefd=False) as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 8192), os.SEEK_SET)
            lines = stream.read(8192).decode("utf-8", errors="replace").strip().splitlines()
        if lines:
            return ValueError(lines[-1])
        return ValueError("tokenizer returned an incomplete calibration batch")

    def encode(self, rows):
        if self._proc is None:
            raise RuntimeError("TokenizerSession must be used as a context manager")
        encoded = []
        for row in rows:
            # Interleave acknowledgements. Writing the entire batch before
            # draining stdout can deadlock when either pipe fills.
            try:
                self._proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except BrokenPipeError as error:
                raise self._failure() from error
            line = self._proc.stdout.readline()
            if not line:
                raise self._failure()
            encoded.append(json.loads(line))
        return encoded

    def __exit__(self, exc_type, exc, tb):
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                code = self._proc.wait(timeout=30)
                if code and exc_type is None:
                    raise self._failure()
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            finally:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
                self._proc = None
                if self._stderr is not None:
                    self._stderr.close()
                    self._stderr = None


def encode_examples(worker, source, rows):
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    call = subprocess.run([str(worker.resolve()), "tokenize-portable", str(source)],
                          input=raw, encoding="utf-8", capture_output=True, timeout=240,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if call.returncode:
        raise ValueError(call.stderr.strip().splitlines()[-1])
    encoded = [json.loads(line) for line in call.stdout.splitlines()]
    if len(encoded) != len(rows):
        raise ValueError("tokenizer returned an incomplete calibration batch")
    return encoded


def _validate_encoded(encoded, maximum, chunk):
    if any(
            not chunk <= row["prompt_tokens"] < len(row["ids"]) <= maximum for row in encoded):
        raise ValueError("every calibration prompt must reach its first chunk and fit the token budget")
    return encoded


def tokenize(worker, source, rows, maximum, chunk):
    return _validate_encoded(encode_examples(worker, source, rows), maximum, chunk)


def tokenize_pair(worker, source, train_rows, eval_rows, maximum, chunk, *, streaming=False):
    """Tokenize train and validation splits in a single worker invocation."""
    if streaming:
        with TokenizerSession(worker, source) as session:
            training = _validate_encoded(session.encode(train_rows), maximum, chunk)
            validation = _validate_encoded(session.encode(eval_rows), maximum, chunk)
        return training, validation
    combined = encode_examples(worker, source, list(train_rows) + list(eval_rows))
    split = len(train_rows)
    return (
        _validate_encoded(combined[:split], maximum, chunk),
        _validate_encoded(combined[split:], maximum, chunk),
    )


def write_sidecar(path, source, config, audit, tensors):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / "sidecar.gguf"
        writer = GGUFWriter(temporary, "photon_hiergen")
        try:
            writer.add_string("photon.source_sha256", source)
            for key, value in config.items():
                writer.add_uint32("photon." + key, value)
            writer.add_string("photon.calibration", json.dumps(audit, ensure_ascii=False, sort_keys=True))
            for name, tensor in tensors.items():
                writer.add_tensor("photon." + name, np.ascontiguousarray(tensor, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        publish_new_file(temporary, path)
