"""Opt-in local Linux build reuse for the fixed, portable shared-library worker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


_BUILD_ENV = ("PATH", "CPLUS_INCLUDE_PATH", "CPATH", "LIBRARY_PATH", "GCC_EXEC_PREFIX",
              "COMPILER_PATH", "SOURCE_DATE_EPOCH", "LD_RUN_PATH", "LD_LIBRARY_PATH",
              "LD_PRELOAD", "LD_AUDIT", "LANG", "LC_ALL")


def _file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _tool_output(args):
    return subprocess.check_output(args, text=True, encoding="utf-8", timeout=30)


def _dependency_paths(compiler, preprocess):
    data = _tool_output([compiler, *preprocess, "-M", "-MT", "photon-dependencies"]).replace("\\\n", "")
    if not data.startswith("photon-dependencies:"):
        raise ValueError("unexpected GCC dependency output")
    paths = [Path(x) for x in shlex.split(data.split(":", 1)[1], comments=False)]
    if not paths or any(not x.is_file() for x in paths):
        raise ValueError("could not resolve all build input headers")
    return paths


def _fingerprint(command, preprocess, library):
    compiler = shutil.which(command[0])
    if compiler is None:
        raise ValueError("g++ compiler not found")
    paths = _dependency_paths(compiler, preprocess)
    paths += [Path(compiler), Path(__file__), Path(__file__).with_name("build.py")]
    paths += [x for x in library.glob("*.so*") if x.is_file()]
    for obj in ("cc1plus", "as", "ld", "collect2"):
        raw = _tool_output([compiler, "-print-prog-name=" + obj]).strip()
        path = raw if Path(raw).is_file() else shutil.which(raw)
        if not path:
            raise ValueError(f"could not resolve compiler component {obj}")
        paths.append(Path(path))
    for obj in ("libstdc++.so", "libgcc_s.so", "libm.so", "libc.so", "Scrt1.o", "crti.o", "crtn.o",
                "crtbeginS.o", "crtendS.o"):
        path = Path(_tool_output([compiler, "-print-file-name=" + obj]).strip())
        if not path.is_file():
            raise ValueError(f"could not resolve compiler library/component {obj}")
        paths.append(path)
    encoded = json.dumps({
        "argv": [str(x) for x in command],
        "platform": os.uname().machine,
        "env_digest": hashlib.sha256(repr(tuple((k, os.getenv(k)) for k in _BUILD_ENV)).encode()).hexdigest(),
        "inputs": sorted((str(path.absolute()), str(path.resolve()), _file_sha(path))
                         for path in set(paths)),
    }, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_cached(command, preprocess, library, binary, *, force=False):
    """Return True for a rebuild, False for a verified artifact cache hit."""
    import fcntl

    stamp = binary.with_name(binary.name + ".build-stamp.json")
    lock = binary.with_name(binary.name + ".build-stamp.lock")
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        before = _fingerprint(command, preprocess, library)
        if not force:
            try:
                old = json.loads(stamp.read_text())
                if old == {"key": before, "artifact_sha256": _file_sha(binary)}:
                    return False
            except (OSError, ValueError):
                pass

        # A failed compile never removes the old worker or publishes an up-to-date stamp.
        with tempfile.TemporaryDirectory(prefix="photon-build-", dir=binary.parent) as d:
            temporary = Path(d) / binary.name
            subprocess.run([*command[:-1], str(temporary)], check=True, timeout=180)
            after = _fingerprint(command, preprocess, library)
            if before != after:
                raise ValueError("build inputs changed during caching; existing worker left unchanged")
            new_stamp = Path(d) / stamp.name
            new_stamp.write_text(json.dumps({"key": after, "artifact_sha256": _file_sha(temporary)}) + "\n")
            temporary.replace(binary)
            new_stamp.replace(stamp)
        return True
