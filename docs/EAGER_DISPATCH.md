# Eager dispatch: dtypes and fallbacks

torch-rbln's eager path decides per op whether to call the compiler or use
CPU fallback. The compiler decides where each part of a compiled program runs.
The direction is to hand ops to the compiler and runtime and let them optimize,
rather than second-guess them in torch-rbln. torch-rbln-side performance
fallbacks are being removed in steps; what remains of them is transitional.
Fallbacks that protect correctness stay.

## What reaches the compiler

The default dispatch dtypes are fp16, bf16, fp32 and int64. For eager ops that
pass the dispatch checks below, the compiler builds a program per op, shape,
and dtype. If the caller supplies `out=`, the result is written to that tensor.
On the NPU, fp32 computation can use a custom float format with reduced
precision and range. Very large magnitudes can saturate and very small ones can
flush to zero.

The pinned compiler keeps ordinary int64 arithmetic on the host with full int64
precision. It can narrow an eligible index operand to int32 at its use in an
NPU computation (rebel-compiler #16880). An int64 result can have
`device="rbln"` with host-backed storage.
`torch.accelerator.get_device_capability()["supported_dtypes"]`
reports fp16, bf16, and fp32, which can reside in NPU memory.

The first call for a new op, shape, and dtype compiles in each process, even
when the entire program runs on the host. Later calls can reuse the program
when the input shapes and dtypes match. Eager programs are not cached on disk.

## When torch-rbln uses CPU fallback

- Ops registered directly to the CPU fallback, which have no device
  implementation.
- Safety and correctness checks: a tracer or dispatch mode, mixed dtypes across
  data operands (a bool predicate such as the `where` condition or the
  `masked_fill` mask is exempt), all-scalar inputs, a storage offset,
  re-entrancy.
- Eager `div` with `rounding_mode="floor"` or `"trunc"` keeps the CPU fallback.
  For int64, this preserves PyTorch's division-by-zero error.
- With `TORCH_RBLN_CHECK_NAN_INF=ON`, NaN/Inf in a floating input also triggers
  CPU fallback unless deploy mode or the `nan_inf` / `all` fallback-disable
  setting overrides it. This host-side scan is off by default; device NaN/Inf
  behavior can differ from CPU PyTorch. See [Configuration](CONFIGURATION.md).
- Unaligned last dims, for now (below).

`torch.rbln.explain()` lists, per op, every op-level CPU fallback torch-rbln
takes, with their wall time: the C++ shim, the boxed fallback for ops without a
device kernel, the Python path, and a compile that fails all run their fallback
inside one scope (`c10::rbln::CpuFallbackScope`), which counts, logs and times
it. An eager op whose compile fails is listed under that op.
A strided copy that bounces through the host and a fallback inside the runtime
are not ops falling back; `explain()` reports them separately, as a host bounce
and as a runtime signal.

## Alignment fallback

The common eager Python path falls back to CPU for tensor arguments whose last
dim is not a multiple of 64. This check does not cover TensorList inputs such as
`cat`/`stack`, separate C++ kernels, or graph mode. It also skips ops whose
device inputs the compiler pads itself: `add`, `sub`, `mul`, `div`, `where`,
`masked_fill`, the small unary ops (`neg`, `abs`, `ceil`, `floor`, `clamp`,
`log`, `rsqrt`, `sigmoid`, `silu`, `sqrt`, `tanh`, `gelu`, `relu`), `maximum`,
`minimum` and the matmul family
(`OpCategories.ALIGN_EXEMPT_OPS` in `tools/codegen/config.py`), plus `softmax`
(its custom handler in `torch_rbln/_internal/register_custom_ops.py`). For
other ops such a shape is costly on the device today:

- the compiler wraps the op in host pad/depad steps, which cost more than the
  compute on small tensors;
- a loop whose shapes keep changing, such as a decode loop with a growing
  attention length, compiles once per shape;
- some unaligned ops do not yet run correctly.

This fallback is transitional and goes away once the compiler handles these
shapes.

To hand unaligned ops to the compiler anyway, set
`TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK=align` (development only; see
`docs/CONFIGURATION.md`). What the compiler does with them is its decision:
`SCHEDULE_HOST_OPS_STAT` in the compile log says how an op was split.

## Extra dtypes

```text
TORCH_RBLN_DISPATCH_DTYPES=<names>    admit more dtypes into the dispatch catalog
```

Names are torch dtype names, comma-separated, as in `torch.<name>`: `float64`,
`int32`, `int16`, `int8`, `uint8`, `bool`, or a torch alias such as
`double`, `int` or `short` (the dispatch dtypes are accepted and already
admitted). It is read once, at `import torch_rbln`, and the same set then
governs both the Python gate and the C++ shim; changing it later has no effect.
A name that is not a torch dtype, or a dtype outside that list, fails the
import with an error that names the variable and the token.

## Boundaries for extra dtypes

- Arithmetic on extra integer dtypes can saturate on the NPU where CPU
  arithmetic wraps. For example, `INT32_MAX + 1` gives different results on the
  two paths.
- The pinned compiler keeps float64 arithmetic on the host at full precision
  even when `TORCH_RBLN_DISPATCH_DTYPES` admits float64. The first call still
  compiles.
- A compiled call such as `where(cpu_mask, a, b)` with `rbln` data operands
  returns an `rbln` tensor. The C++ boxed fallback can put the result on the
  first argument's device. Move the operands explicitly if placement matters.
- For small tensors, a device launch can cost more than the host computation.
