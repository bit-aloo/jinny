mod common;

use common::{Tolerance, assert_allclose, for_each_config, rand_uniform};
use llm_lab::basics::linear;
use mlx_rs::{
    Array, Dtype, array,
    module::{Module, Param},
    nn, random,
};

fn reference_linear(x: &Array, w: &Array, bias: Option<&Array>) -> Array {
    let mut layer = nn::Linear {
        weight: Param::new(w.clone()),
        bias: Param::new(bias.cloned()),
    };
    layer.forward(x).unwrap()
}

#[test]
fn linear_worked_example() {
    let x = array!([1.0f32, 2.0, 3.0]);
    let w = array!([[1.0f32, 0.0, -1.0], [2.0, 1.0, 0.0]]);
    let b = array!([0.5f32, -0.5]);
    let tol = Tolerance::for_dtype(Dtype::Float32);

    let y = linear(&x, &w, Some(&b)).unwrap();
    assert_allclose(&y, &array!([-1.5f32, 3.5]), tol);

    let y = linear(&x, &w, None).unwrap();
    assert_allclose(&y, &array!([-2.0f32, 4.0]), tol);
}

#[test]
fn linear_matches_mlx() {
    random::seed(0).unwrap();
    for_each_config(|dtype| {
        let tol = Tolerance::for_dtype(dtype);
        for _ in 0..100 {
            let x = rand_uniform(&[10, 12], dtype);
            let w = rand_uniform(&[10, 12], dtype);
            let b = rand_uniform(&[10], dtype);

            let ours = linear(&x, &w, Some(&b)).unwrap();
            assert_eq!(ours.dtype(), dtype);
            assert_allclose(&ours, &reference_linear(&x, &w, Some(&b)), tol);

            let ours = linear(&x, &w, None).unwrap();
            assert_allclose(&ours, &reference_linear(&x, &w, None), tol);
        }
    });
}

#[test]
fn linear_keeps_leading_dimensions() {
    random::seed(1).unwrap();
    for_each_config(|dtype| {
        let x = rand_uniform(&[2, 3, 4, 6], dtype);
        let w = rand_uniform(&[5, 6], dtype);
        let b = rand_uniform(&[5], dtype);

        let ours = linear(&x, &w, Some(&b)).unwrap();
        assert_eq!(ours.shape(), &[2, 3, 4, 5]);
        assert_allclose(
            &ours,
            &reference_linear(&x, &w, Some(&b)),
            Tolerance::for_dtype(dtype),
        );
    });
}