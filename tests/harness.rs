use std::{array, cell::RefCell};

use mlx_rs::{Array, Device, Dtype, array, random, with_device};

use crate::common::{Tolerance, assert_allclose, for_each_config, rand_uniform};

mod common;



fn f32_tol() -> Tolerance {
    Tolerance::for_dtype(Dtype::Float32)
}

#[test]
fn identical_array_pass() {
    let a = array!([1.0f32,2.0,3.8]);
    assert_allclose(&a, &a, f32_tol());
}


#[test]
fn inside_tolerance_passes() {
    assert_allclose(&array!([1.000005f32]), &array!([1.0f32]), f32_tol());
}

#[test]
#[should_panic(expected = "values differ")]
fn outside_tolerance_panics() {
    assert_allclose(&array!([1.0001f32]), &array!([1.0f32]), f32_tol());
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn shape_mismatch_panics() {
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = Array::from_slice(&data, &[2, 3]);
    let b = Array::from_slice(&data, &[3, 2]);
    assert_allclose(&a, &b, f32_tol());
}

#[test]
#[should_panic(expected = "values differ")]
fn nan_panics() {
    assert_allclose(&array!([f32::NAN]), &array!([1.0f32]), f32_tol());
}

#[test]
fn equal_infinities_pass() {
    let a = array!([f32::NEG_INFINITY, 0.0]);
    assert_allclose(&a, &a, f32_tol());
}

#[test]
fn same_seed_gives_same_draw() {
    random::seed(42).unwrap();
    let a = rand_uniform(&[2, 3], Dtype::Float16);
    random::seed(42).unwrap();
    let b = rand_uniform(&[2, 3], Dtype::Float16);

    assert_eq!(a.shape(), &[2, 3]);
    assert_eq!(a.dtype(), Dtype::Float16);
    assert_allclose(&a, &b, Tolerance { rtol: 0.0, atol: 0.0 });
}

#[test]
fn cpu_and_gpu_matmul_agree() {
    random::seed(0).unwrap();
    let a = rand_uniform(&[4, 5], Dtype::Float32);
    let b = rand_uniform(&[5, 4], Dtype::Float32);

    let on_cpu = with_device(Device::cpu(), || a.matmul(&b).unwrap());
    let on_gpu = with_device(Device::gpu(), || a.matmul(&b).unwrap());
    assert_allclose(&on_gpu, &on_cpu, f32_tol());
}

#[test]
fn for_each_config_visits_every_combination() {
    let seen = RefCell::new(Vec::new());
    for_each_config(|dtype| seen.borrow_mut().push(dtype));
    assert_eq!(
        *seen.borrow(),
        [Dtype::Float32, Dtype::Float16, Dtype::Float32, Dtype::Float16]
    );
}