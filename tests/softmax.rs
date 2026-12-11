mod common;

use common::{Tolerance, assert_allclose, for_each_config, rand_uniform};
use llm_lab::basics::softmax;
use mlx_rs::{Dtype, array, ops, random};

#[test]
fn softmax_worked_example() {
    let x = array!([1.0f32, 2.0, 3.0]);
    let expected = array!([0.09003057f32, 0.24472847, 0.66524096]);
    let y = softmax(&x, -1).unwrap();
    assert_allclose(&y, &expected, Tolerance::for_dtype(Dtype::Float32));
}

#[test]
fn softmax_survives_large_inputs() {
    for_each_config(|dtype| {
        let small = array!([0.0f32, 1.0, 2.0]).as_dtype(dtype).unwrap();
        let large = array!([1000.0f32, 1001.0, 1002.0]).as_dtype(dtype).unwrap();
        let expected = softmax(&small, -1).unwrap();
        let y = softmax(&large, -1).unwrap();
        assert_allclose(&y, &expected, Tolerance::for_dtype(dtype));
    });
}

#[test]
fn softmax_matches_mlx() {
    random::seed(0).unwrap();
    for_each_config(|dtype| {
        for _ in 0..100 {
            let x = rand_uniform(&[10, 10], dtype);
            let ours = softmax(&x, -1).unwrap();
            let reference = ops::softmax_axis(&x, -1, None).unwrap();
            assert_eq!(ours.dtype(), dtype);
            assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
        }
    });
}

#[test]
fn softmax_over_another_axis() {
    random::seed(1).unwrap();
    for_each_config(|dtype| {
        let x = rand_uniform(&[3, 4, 5], dtype);
        let ours = softmax(&x, 1).unwrap();
        let reference = ops::softmax_axis(&x, 1, None).unwrap();
        assert_eq!(ours.shape(), &[3, 4, 5]);
        assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
    });
}