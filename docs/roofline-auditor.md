# Read-only roofline and C++ source diagnostics

Independent diagnostic adapted from the idea in [PR #122](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/122).
It does not run the engine, load weights, modify files, publish data, measure speed, or alter HierGen/RecGen.

From a checkout you can use standard Python (no NumPy):

```sh
python -B -m photon_adapter.roofline_auditor linear --batch 21 --d-in 2304 --d-out 2304 \
  --weight-bytes 2 --activation-bytes 2 --peak-tflops 2 --bandwidth-gbs 100
python -B -m photon_adapter.roofline_auditor scan-cpp src/hiergen_model.h
```

The first command uses an ideal dense projection with one weight read, one input read and
one output write. It is not an estimate of cache behavior, traffic measured on hardware,
or achievable tokens per second. Its crossing is from the same FLOPs/bytes expression
as its regime decision. Numbers which may be fractional are serialized as exact rational
strings. Scalar inputs accept bounded positive integers, decimals, or fractions
without scientific notation. No finite crossing is reported as JSON `null`; equality is compute-bound by
the convention used here.

The second command reads one regular UTF-8 file up to 1 MiB and reports only line numbers
of lexical `std::vector<` mentions inside braced `for`/`while` loops. This is not a
compiler or profiler. It does not preprocess includes/macros, follow calls, determine
ownership/allocation behavior or measure hotness/redundancy. Empty results do not
exclude allocations. Non-regular, unavailable, oversized, or malformed files fail
with a nonzero return code. Both commands emit JSON to stdout on success.
