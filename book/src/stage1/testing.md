# Testing against MLX

We build every piece from primitive array operations. MLX already ships
finished versions of most of them, so each test runs ours and MLX's on the same
random input and compares the results.

## Comparing arrays

Floating-point results rarely match bit for bit. `assert_allclose` accepts a
pair of values when

`|actual - expected| <= atol + rtol * |expected|`

The absolute term covers values near zero and the relative term covers large
ones. The tolerances depend on the element type:

| Dtype | rtol | atol |
|---|---|---|
| f32 | 1e-5 | 1e-6 |
| f16 | 5e-2 | 1e-3 |
| bf16 | 5e-2 | 1e-2 |

A 16-bit float holds about three decimal digits, which is why its tolerances
are so loose. Two special cases: equal infinities count as equal, and a NaN on
either side always fails.

## Devices and dtypes

`for_each_config` runs a test body four times: on the CPU and the GPU, in f32
and in f16. MLX is lazy, and an operation remembers the device that was active
when it was built, so the arrays have to be built inside the closure.

Each test seeds the random generator first, so a failure repeats on the next
run.

## Full precision on the GPU

By default MLX runs f32 matrix products on this GPU at reduced precision. The
same product on the CPU and the GPU differed by about 1e-3, far outside the f32
tolerance. `.cargo/config.toml` turns that off for our tests:

```toml
[env]
MLX_ENABLE_TF32 = "0"
RUST_TEST_THREADS = "1"
```

One test multiplies the same matrices on both devices and fails if this setting
is ever lost. The second line runs the tests one at a time. That is a
precaution: MLX's GPU backend has reported problems under concurrent use.
