"""Read-only diagnostics inspired by PR #122; no inference or benchmarking."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import stat
import sys

MAX_BYTES = 1024 * 1024
MODEL = "ideal_linear_single_weight_read"
_TOKEN = re.compile(
    r'(?P<skip>\#[^\n]*(?:\\\n[^\n]*)*|//[^\n]*|/\*.*?\*/'
    r'|(?:u8|u|U|L)?R"(?P<rawdel>[^\s()\\]{0,16})\(.*?\)(?P=rawdel)"'
    r'|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27)'
    r'|(?P<word>[A-Za-z_]\w*|::|[(){}<>;])',
    re.S,
)


def _positive(value: Fraction | str | int, name: str) -> Fraction:
    s = str(value)
    if len(s) > 64 or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+|[0-9]+/[0-9]+)", s):
        raise ValueError(f"{name} must be a positive integer, decimal, or fraction (at most 64 characters)")
    try:
        v = Fraction(s)
    except (ValueError, ZeroDivisionError) as err:
        raise ValueError(f"{name} is not a positive rational number") from err
    if v <= 0 or v.numerator.bit_length() > 512 or v.denominator.bit_length() > 512:
        raise ValueError(f"{name} must be positive and bounded")
    return v


def linear_roofline(batch, d_in, d_out, weight_bytes, activation_bytes, peak_tflops, bandwidth_gbs):
    """Return ideal FLOPs/byte and exact batch crossing for a linear projection."""
    for value, name in ((batch, "batch"), (d_in, "d_in"), (d_out, "d_out")):
        if type(value) is not int or not 1 <= value <= 10**12:
            raise ValueError(f"{name} must be an integer in [1, 10^12]")
    wb = _positive(weight_bytes, "weight bytes")
    ab = _positive(activation_bytes, "activation bytes")
    peak = _positive(peak_tflops, "peak TFLOP/s")
    bw = _positive(bandwidth_gbs, "bandwidth GB/s")
    w = d_in * d_out
    ridge = 1000 * peak / bw
    wt = w * wb
    at = (d_in + d_out) * ab
    traffic = wt + batch * at
    flops = 2 * w * batch
    ai = flops / traffic
    gap = 2 * w - ridge * at
    cross = ridge * wt / gap if gap > 0 else None
    integer_cross = max(1, -(-cross.numerator // cross.denominator)) if cross is not None else None
    return {
        "model": MODEL,
        "assumption": "one weight read plus one input read and one output write; not measured",
        "batch": batch,
        "flops": flops,
        "weight_bytes": str(wt),
        "input_and_output_bytes": str(batch * at),
        "total_bytes": str(traffic),
        "arithmetic_intensity_flops_per_byte": str(ai),
        "ridge_flops_per_byte": str(ridge),
        "regime": "compute_bound" if ai >= ridge else "memory_bound",
        "continuous_crossing": str(cross) if cross is not None else None,
        "first_compute_bound_integer_batch": integer_cross,
    }


def _read_source(path: Path) -> str:
    """Read one bounded regular file. No subprocesses, includes, or writes."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("source must be a regular file")
        if info.st_size > MAX_BYTES:
            raise ValueError(f"source exceeds {MAX_BYTES} bytes")
        raw = file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError(f"source exceeds {MAX_BYTES} bytes")
    return raw.decode("utf-8")


def scan_cpp_vector_mentions(path: Path):
    """Find lexical std::vector mentions nested inside explicit braced loops."""
    source = _read_source(path)
    newlines = [m.start() for m in re.finditer(r"\n", source)]
    tokens = [(m["word"], m.start()) for m in _TOKEN.finditer(source) if m["word"]]
    parens = []
    closes = {}
    for i, (token, _) in enumerate(tokens):
        if token == "(":
            parens.append(i)
        elif token == ")" and parens:
            closes[parens.pop()] = i
    braced_loops = set()
    for i, (token, _) in enumerate(tokens[:-1]):
        if token in ("for", "while") and tokens[i + 1][0] == "(":
            end = closes.get(i + 1)
            if end is not None and end + 1 < len(tokens) and tokens[end + 1][0] == "{":
                braced_loops.add(end + 1)
    braces = []
    loops = 0
    lines = set()
    for i, (token, start) in enumerate(tokens):
        if token == "{":
            braces.append(i in braced_loops)
            loops += braces[-1]
        elif token == "}" and braces:
            loops -= braces.pop()
        elif loops and token == "std" and [x[0] for x in tokens[i + 1:i + 4]] == ["::", "vector", "<"]:
            lines.add(bisect_right(newlines, start) + 1)
    return {
        "diagnostic": "lexical_std_vector_mentions_in_braced_loops",
        "path": str(path),
        "limitations": "lexical hints only; not an allocation, hotness or redundancy proof; no preprocessing",
        "hint_lines": sorted(lines),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    roof = modes.add_parser("linear", help="ideal roofline estimate for a dense linear projection")
    for name in ("batch", "d-in", "d-out"):
        roof.add_argument(f"--{name}", type=int, required=True)
    for name in ("weight-bytes", "activation-bytes", "peak-tflops", "bandwidth-gbs"):
        roof.add_argument(f"--{name}", required=True)
    src = modes.add_parser("scan-cpp", help="find lexical hints in one local C++ source file")
    src.add_argument("path", type=Path)
    args = p.parse_args(argv)
    try:
        if args.mode == "linear":
            result = linear_roofline(
                args.batch, args.d_in, args.d_out, args.weight_bytes,
                args.activation_bytes, args.peak_tflops, args.bandwidth_gbs,
            )
        else:
            result = scan_cpp_vector_mentions(args.path)
    except (OSError, ValueError) as err:
        p.error(str(err))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
