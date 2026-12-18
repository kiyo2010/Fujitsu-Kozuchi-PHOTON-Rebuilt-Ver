"""PHOTON v1 single-file container."""
import errno
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


MAGIC=b"PHOTON1\n"
ALIGNMENT=4096
HEADER_LIMIT=128*1024
PARTS=("base.gguf","hierarchy.gguf")
RECEIPT_NAME=".photon-cache-receipt.json"
SAMPLE_BYTES=1024*1024
COPY_CHUNK_BYTES=4*1024*1024


def aligned(offset):
    return (offset+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _sample_slices(size):
    if size <= 4 * SAMPLE_BYTES:
        return [(0, size)]
    span = size - SAMPLE_BYTES
    slices = []
    for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
        offset = max(0, min(span, int(frac * span)))
        slices.append((offset, offset + SAMPLE_BYTES))
    return slices



def sampled_fingerprint(path,size):
    """Hash up to four 1 MiB slices (start, 33%, 66%, end) for O(1) warm-cache checks."""
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        if size<=4*SAMPLE_BYTES:
            while data:=stream.read(SAMPLE_BYTES):
                digest.update(data)
            return digest.hexdigest()
        for offset, end in _sample_slices(size):
            stream.seek(offset)
            data = stream.read(end - offset)
            if len(data)!=SAMPLE_BYTES:
                raise ValueError("truncated cached PHOTON payload")
            digest.update(data)
    return digest.hexdigest()


def _build_receipt(folder,entries,precomputed_samples=None):
    receipt={"version":1,"entries":{}}
    precomputed_samples = precomputed_samples or {}
    for entry in entries:
        path=folder/entry["name"]
        st=path.stat()
        if st.st_size != entry["size"]:
            raise ValueError(f"cached PHOTON payload fingerprint mismatch: {entry['name']}")
        inline = precomputed_samples.get(entry["name"])
        receipt["entries"][entry["name"]]={
            "size":entry["size"],
            "mtime_ns":st.st_mtime_ns,
            "ino":st.st_ino,
            "sha256":entry["sha256"],
            "sampled_sha256":inline if inline is not None else sampled_fingerprint(path,entry["size"]),
        }
    return receipt


def publish_new_file(source, destination):
    """Publish a complete file atomically, never replacing an existing path."""
    if os.name == "nt":
        os.rename(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError as link_error:
        if link_error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EXDEV):
            raise
        import sys
        if not sys.platform.startswith("linux"):
            raise
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            rename_noreplace = libc.renameat2
        except AttributeError:
            raise link_error from None
        rename_noreplace.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint,
        ]
        rename_noreplace.restype = ctypes.c_int
        AT_FDCWD, RENAME_NOREPLACE = -100, 1
        if rename_noreplace(AT_FDCWD, os.fsencode(source), AT_FDCWD,
                            os.fsencode(destination), RENAME_NOREPLACE) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), destination) from link_error



def _write_receipt(folder, entries, precomputed_samples=None):
    receipt = _build_receipt(folder, entries, precomputed_samples)
    payload=json.dumps(receipt,separators=(",",":"))
    tmp_path=None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=folder,
            prefix=RECEIPT_NAME+".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path=Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path,folder/RECEIPT_NAME)
        tmp_path=None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fast_verify_cached(folder,entries):
    receipt_path=folder/RECEIPT_NAME
    if not receipt_path.is_file():
        return False
    try:
        receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError,ValueError):
        return False
    if not isinstance(receipt,dict) or receipt.get("version")!=1:
        return False
    rec_entries=receipt.get("entries")
    if not isinstance(rec_entries,dict):
        return False
    for entry in entries:
        rec=rec_entries.get(entry["name"])
        if not isinstance(rec,dict):
            return False
        path=folder/entry["name"]
        st=path.stat()
        if st.st_size!=entry["size"]:
            raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
        if (rec.get("size")!=entry["size"]
                or rec.get("sha256")!=entry["sha256"]
                or rec.get("mtime_ns")!=st.st_mtime_ns
                or rec.get("ino")!=st.st_ino):
            return False
        if sampled_fingerprint(path,entry["size"])!=rec.get("sampled_sha256"):
            raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
    return True


def copy_verified(source,destination,length,expected):
    digest=hashlib.sha256()
    remaining=length
    while remaining:
        data=source.read(min(remaining,8*1024*1024))
        if not data:
            raise ValueError("truncated PHOTON payload")
        remaining-=len(data)
        digest.update(data)
        destination.write(data)
    if digest.hexdigest()!=expected:
        raise ValueError("PHOTON payload fingerprint mismatch")


def copy_verified_with_sample(source, destination, length, expected, *, pipelined=False):
    """Copy, verify full SHA-256, and compute cache receipt slices in the same pass.

    An optional one-writer pipeline holds at most two immutable chunks in memory.
    Wait for each write result before reusing resources or publishing a receipt.
    """
    if length < 0:
        raise ValueError("PHOTON payload length must be nonnegative")
    digest = hashlib.sha256()
    sample_digest = hashlib.sha256()
    slices = _sample_slices(length)

    def write(data):
        if destination.write(data) != len(data):
            raise OSError("short write while extracting PHOTON payload")

    def consume(pool=None):
        pending = None
        position = 0
        while position < length:
            data = source.read(min(COPY_CHUNK_BYTES, length - position))
            if not data:
                raise ValueError("truncated PHOTON payload")
            digest.update(data)
            end = position + len(data)
            view = memoryview(data)
            for low, high in slices:
                left, right = max(position, low), min(end, high)
                if left < right:
                    sample_digest.update(view[left - position:right - position])
            if pool is None:
                write(data)
            else:
                if pending is not None:
                    pending.result()
                pending = pool.submit(write, data)
            position = end
        if pending is not None:
            pending.result()

    if pipelined and length > COPY_CHUNK_BYTES:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            consume(pool)
    else:
        consume()
    if digest.hexdigest() != expected:
        raise ValueError("PHOTON payload fingerprint mismatch")
    return sample_digest.hexdigest()


def pack(manifest,destination):
    from converter import PORTABLE
    if manifest.get("format")!=PORTABLE:
        raise ValueError("pack expects a portable HierGen manifest")
    if destination.suffix.lower()!=".photon":
        raise ValueError("output path must end in .photon")
    hierarchy=dict(manifest["hierarchy"])
    files=[Path(manifest["source"]["path"]),Path(hierarchy["weights"])]
    fingerprints=[hierarchy["source_sha256"],hierarchy["weights_sha256"]]
    hierarchy["weights"]=PARTS[1]
    manifest={**manifest,"source":{**manifest["source"],"path":PARTS[0]},"hierarchy":hierarchy}
    entries=[]
    offset=0
    for name,path,checksum in zip(PARTS,files,fingerprints,strict=True):
        length=path.stat().st_size
        entries.append({"name":name,"offset":offset,"size":length,"sha256":checksum})
        offset=aligned(offset+length)
    header=json.dumps({"format":"photon-container","version":1,"entries":entries,"runtime":manifest},
        separators=(",",":"),ensure_ascii=False).encode("utf-8")
    if len(header)>HEADER_LIMIT:
        raise ValueError("PHOTON header exceeds limit")
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary=Path(folder)/"output.photon"
        with temporary.open("wb") as output:
            output.write(MAGIC+struct.pack("<Q",len(header))+header)
            origin=aligned(output.tell())
            for entry,path in zip(entries,files,strict=True):
                output.seek(origin+entry["offset"])
                with path.open("rb") as source:
                    copy_verified(source,output,entry["size"],entry["sha256"])
                    if source.read(1):
                        raise ValueError(f"file grew while packing: {path}")
            output.flush()
            os.fsync(output.fileno())
        publish_new_file(temporary, destination)
    return destination.resolve()


def inspect(stream):
    from converter import PORTABLE
    prefix=stream.read(16)
    if len(prefix)!=16 or prefix[:8]!=MAGIC:
        raise ValueError("invalid PHOTON v1 file header")
    length=struct.unpack("<Q",prefix[8:])[0]
    if not 1<=length<=HEADER_LIMIT:
        raise ValueError("invalid PHOTON header length")
    raw=stream.read(length)
    if len(raw)!=length:
        raise ValueError("truncated PHOTON header")
    header=json.loads(raw)
    if (not isinstance(header,dict) or header.get("format")!="photon-container"
            or type(header.get("version")) is not int or header["version"]!=1):
        raise ValueError("unsupported PHOTON container version")
    entries=header["entries"]
    if tuple(x["name"] for x in entries)!=PARTS:
        raise ValueError("invalid PHOTON payload list")
    runtime=header["runtime"]
    if runtime["format"]!=PORTABLE:
        raise ValueError("unsupported PHOTON runtime configuration")
    hierarchy=runtime["hierarchy"]
    source=runtime["source"]
    checksums=(hierarchy["source_sha256"],hierarchy["weights_sha256"])
    if (source["path"],hierarchy["weights"])!=PARTS:
        raise ValueError("invalid PHOTON managed paths")
    offset=0
    for entry,checksum in zip(entries,checksums,strict=True):
        if (type(entry["size"]) is not int or entry["size"]<=0
                or type(entry["offset"]) is not int or entry["offset"]!=offset):
            raise ValueError("invalid PHOTON payload extent")
        if (entry["sha256"]!=checksum or not isinstance(checksum,str) or len(checksum)!=64
                or any(c not in "0123456789abcdef" for c in checksum)):
            raise ValueError("invalid PHOTON payload fingerprint")
        offset=aligned(offset+entry["size"])
    start=aligned(16+length)
    expected=start+entries[-1]["offset"]+entries[-1]["size"]
    stream.seek(0,os.SEEK_END)
    if stream.tell()!=expected or entries[0]["size"]!=source["bytes"]:
        raise ValueError("unexpected PHOTON file size")
    return header,start,sha(raw)


def inspect_bundle_file(path, *, verify_payloads=False):
    """Read validated container metadata; optionally stream checksums without extracting."""
    path = Path(path)
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        header, start, key = inspect(stream)
        if verify_payloads:
            class Discard:
                def write(self, data):
                    return len(data)
            for entry in header["entries"]:
                stream.seek(start + entry["offset"])
                copy_verified(stream, Discard(), entry["size"], entry["sha256"])
        after = os.fstat(stream.fileno())
        get_identity = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_ctime_ns, x.st_mtime_ns)
        if get_identity(before) != get_identity(after) or get_identity(after) != get_identity(path.stat()):
            raise ValueError("photon container changed during inspection")
    return {"format": header["format"], "version": header["version"], "header_sha256": key,
            "payloads_verified": verify_payloads,
            "entries": header["entries"], "runtime": header["runtime"]}


def resolve(bundle,cache,*,verify_cache=False,pipeline_io=False):
    from converter import digest
    if bundle.suffix.lower()!=".photon":
        raise ValueError("runtime input must be a .photon file")
    with bundle.open("rb") as stream:
        header,start,key=inspect(stream)
        cache.mkdir(parents=True,exist_ok=True)
        folder=cache/key
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                new=Path(temporary)/"bundle"
                new.mkdir()
                samples = {}
                for entry in header["entries"]:
                    stream.seek(start+entry["offset"])
                    with (new/entry["name"]).open("xb") as output:
                        samples[entry["name"]] = copy_verified_with_sample(
                            stream, output, entry["size"], entry["sha256"], pipelined=pipeline_io,
                        )
                _write_receipt(new, header["entries"], samples)
                try:
                    new.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
                else:
                    return runtime_config(header,folder)
        if not verify_cache and _fast_verify_cached(folder,header["entries"]):
            return runtime_config(header,folder)
        for entry in header["entries"]:
            path=folder/entry["name"]
            if path.stat().st_size!=entry["size"] or digest(path)!=entry["sha256"]:
                raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
        try:
            _write_receipt(folder,header["entries"])
        except OSError:
            pass
    return runtime_config(header,folder)


def runtime_config(header,folder):
    runtime=header["runtime"]
    runtime["source"]["path"]=str((folder/PARTS[0]).resolve())
    runtime["hierarchy"]["weights"]=str((folder/PARTS[1]).resolve())
    return runtime
