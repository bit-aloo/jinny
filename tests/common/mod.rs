#![allow(dead_code)]

use std::cmp::min;

use mlx_rs::{Array, Device, Dtype, with_device};

pub const DTYPES: [Dtype; 2] = [Dtype::Float32, Dtype::Float16];

#[derive(Clone, Copy, Debug)]
pub struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
}

impl Tolerance {
    pub fn for_dtype(dtype: Dtype) -> Self {
        match dtype {
            Dtype::Float32 => Tolerance { rtol: 1e-5, atol: 1e-6 },
            Dtype::Float16 => Tolerance { rtol: 5e-2, atol: 1e-3 },
            Dtype::Bfloat16 => Tolerance { rtol: 5e-2, atol: 1e-2 },
            _ =>  panic!("{dtype:?}")
        }
    }
}

#[track_caller]
pub fn assert_allclose(actual: &Array, expected: &Array, tol: Tolerance) {
    assert_eq!(actual.shape(), expected.shape(), "shape mismatch");
    let actual = actual.as_dtype(Dtype::Float32).unwrap();
    let expected = expected.as_dtype(Dtype::Float32).unwrap();

    let actual = actual.as_slice::<f32>();
    let expected = expected.as_slice::<f32>();

    let mut mismatch_count = 0;
    let mut worst: Option<(usize, f64, f64, f64)> = None;
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let (a, e) = (a as f64, e as f64);
        if a == e {
            continue;
        }
        let diff = (a - e).abs();
        let limit = tol.atol + tol.rtol*e.abs();
        if diff > limit || diff.is_nan() {
            mismatch_count += 1;
            let is_worse = match worst {
                None =>  true,
                Some((_, _, _, worst_diff)) => diff > worst_diff || diff.is_nan()
            };
            if is_worse {
                worst = Some((index, a, e, diff));
            }
        }
    }

    if let Some((index, a, e, diff)) = worst {
        panic!(
            "{mismatch_count} of {} values differ; worst at index {index}: \
             actual {a}, expected {e}, diff {diff:.3e} (rtol {:e}, atol {:e})",
            actual.len(),
            tol.rtol,
            tol.atol,
        );
    }
}

pub fn rand_uniform(shape: &[i32], dtype: Dtype) -> Array {
    mlx_rs::random::uniform::<_, f32>(0.0f32, 1.0f32, shape, None).unwrap().as_dtype(dtype).unwrap()
}

pub fn for_each_config(f: impl Fn(Dtype)) {
    for (name, device) in [("cpu", Device::cpu()), ("gpu", Device::gpu())] {
        with_device(device, || {
            for dtype in DTYPES {
                eprintln!("config:  device={name} dtype={dtype:?}");
                f(dtype);
            }
        });
    }
}
