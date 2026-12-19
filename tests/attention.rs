mod common;

use common::{Tolerance, assert_allclose, for_each_config, rand_uniform};
use llm_lab::attention::scaled_dot_product_attention_simple;
use mlx_rs::{Array, Dtype, array, fast, ops, random};

const L: i32 = 4;
const D: i32 = 5;
const BATCH_SHAPES: [&[i32]; 4] = [&[], &[2], &[2, 3], &[2, 3, 3]];

fn with_batch(batch: &[i32], tail: &[i32]) -> Vec<i32> {
    [batch, tail].concat()
}

fn reference_attention(
    query: &Array,
    key: &Array,
    value: &Array,
    scale: f32,
    mask: Option<&Array>,
) -> Array {
    let q = query.reshape(&[1, -1, L, D]).unwrap();
    let k = key.reshape(&[1, -1, L, D]).unwrap();
    let v = value.reshape(&[1, -1, L, D]).unwrap();
    let out = match mask {
        Some(mask) => {
            let mask = mask.reshape(&[1, -1, L, L]).unwrap();
            fast::scaled_dot_product_attention(&q, &k, &v, scale, &mask, None).unwrap()
        }
        None => fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None).unwrap(),
    };
    out.reshape(query.shape()).unwrap()
}

#[test]
fn attention_worked_example() {
    let q = array!([[2.0f32, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]);
    let k = q.clone();
    let v = array!([[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);
    let tol = Tolerance::for_dtype(Dtype::Float32);

    let y = scaled_dot_product_attention_simple(&q, &k, &v, None, None).unwrap();
    let expected = array!([
        [1.476812f32, 2.476812, 3.476812, 4.476812],
        [4.523188, 5.523188, 6.523188, 7.523188]
    ]);
    assert_allclose(&y, &expected, tol);

    let mask = array!([[0.0f32, f32::NEG_INFINITY], [0.0, 0.0]]);
    let y = scaled_dot_product_attention_simple(&q, &k, &v, None, Some(&mask)).unwrap();
    let expected = array!([
        [1.0f32, 2.0, 3.0, 4.0],
        [4.523188, 5.523188, 6.523188, 7.523188]
    ]);
    assert_allclose(&y, &expected, tol);
}

#[test]
fn attention_matches_mlx() {
    random::seed(0).unwrap();
    for_each_config(|dtype| {
        for batch in BATCH_SHAPES {
            let shape = with_batch(batch, &[L, D]);
            for _ in 0..100 {
                let q = rand_uniform(&shape, dtype);
                let k = rand_uniform(&shape, dtype);
                let v = rand_uniform(&shape, dtype);

                let ours = scaled_dot_product_attention_simple(&q, &k, &v, None, None).unwrap();
                let scale = 1.0 / (D as f32).sqrt();
                let reference = reference_attention(&q, &k, &v, scale, None);

                assert_eq!(ours.dtype(), dtype);
                assert_eq!(ours.shape(), shape.as_slice());
                assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
            }
        }
    });
}

#[test]
fn attention_with_scale_and_mask_matches_mlx() {
    random::seed(1).unwrap();
    for_each_config(|dtype| {
        for batch in BATCH_SHAPES {
            let shape = with_batch(batch, &[L, D]);
            let mask_shape = with_batch(batch, &[L, L]);
            for _ in 0..100 {
                let q = rand_uniform(&shape, dtype);
                let k = rand_uniform(&shape, dtype);
                let v = rand_uniform(&shape, dtype);
                let mask = rand_uniform(&mask_shape, dtype);

                let ours =
                    scaled_dot_product_attention_simple(&q, &k, &v, Some(0.5), Some(&mask))
                        .unwrap();
                let reference = reference_attention(&q, &k, &v, 0.5, Some(&mask));

                assert_eq!(ours.dtype(), dtype);
                assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
            }
        }
    });
}

#[test]
fn attention_mask_broadcasts_over_batch() {
    random::seed(2).unwrap();
    for_each_config(|dtype| {
        let q = rand_uniform(&[2, 3, L, D], dtype);
        let k = rand_uniform(&[2, 3, L, D], dtype);
        let v = rand_uniform(&[2, 3, L, D], dtype);
        let mask = array!([
            [0.0f32, -0.5, -1.0, -1.5],
            [-1.5, 0.0, -0.5, -1.0],
            [-1.0, -1.5, 0.0, -0.5],
            [-0.5, -1.0, -1.5, 0.0]
        ])
        .as_dtype(dtype)
        .unwrap();

        let ours =
            scaled_dot_product_attention_simple(&q, &k, &v, Some(0.5), Some(&mask)).unwrap();
        let full_mask = ops::broadcast_to(&mask, &[2, 3, L, L]).unwrap();
        let reference = reference_attention(&q, &k, &v, 0.5, Some(&full_mask));

        assert_eq!(ours.shape(), &[2, 3, L, D]);
        assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
    });
}