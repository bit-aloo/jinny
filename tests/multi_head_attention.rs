mod common;

use common::{Tolerance, assert_allclose, for_each_config, rand_uniform};
use llm_lab::attention::SimpleMultiHeadAttention;
use mlx_rs::{
    Array, Dtype, array,
    module::{Module, Param},
    nn,
    quantization::MaybeQuantized,
    random,
};

// The built-in layer stores each projection as a Linear layer that may or may
// not be quantized; Original(..) is the plain, unquantized form.
fn reference_projection(w: &Array) -> MaybeQuantized<nn::Linear> {
    MaybeQuantized::Original(nn::Linear {
        weight: Param::new(w.clone()),
        bias: Param::new(None),
    })
}

fn reference_multi_head_attention(
    num_heads: i32,
    [wq, wk, wv, wo]: [&Array; 4],
    query: &Array,
    key: &Array,
    value: &Array,
    mask: Option<&Array>,
) -> Array {
    let mut layer = nn::MultiHeadAttention {
        num_heads,
        query_proj: reference_projection(wq),
        key_proj: reference_projection(wk),
        value_proj: reference_projection(wv),
        output_proj: reference_projection(wo),
    };
    // forward: runs the layer. It accepts the inputs as a tuple.
    layer.forward((query, key, value, mask)).unwrap()
}

#[test]
fn heads_work_on_separate_slices() {
    let identity = array!([[1.0f32, 0.0], [0.0, 1.0]]);
    let layer = SimpleMultiHeadAttention::new(
        2,
        2,
        identity.clone(),
        identity.clone(),
        identity.clone(),
        identity.clone(),
    );
    let x = array!([[[1.0f32, 0.0], [0.0, 2.0]]]);

    let y = layer.forward(&x, &x, &x, None).unwrap();

    let expected = array!([[[0.7310586f32, 1.0], [0.5, 1.9640276]]]);
    assert_allclose(&y, &expected, Tolerance::for_dtype(Dtype::Float32));
}

#[test]
fn multi_head_attention_matches_mlx() {
    const L: i32 = 11;
    const D: i32 = 9;
    const H: i32 = 3;
    const N: i32 = 10;
    const E: i32 = H * D;

    random::seed(0).unwrap();
    for_each_config(|dtype| {
        for _ in 0..100 {
            let query = rand_uniform(&[N, L, E], dtype);
            let key = rand_uniform(&[N, L, E], dtype);
            let value = rand_uniform(&[N, L, E], dtype);
            let wq = rand_uniform(&[E, E], dtype);
            let wk = rand_uniform(&[E, E], dtype);
            let wv = rand_uniform(&[E, E], dtype);
            let wo = rand_uniform(&[E, E], dtype);
            let mask = rand_uniform(&[L, L], dtype);

            let reference = reference_multi_head_attention(
                H,
                [&wq, &wk, &wv, &wo],
                &query,
                &key,
                &value,
                Some(&mask),
            );
            let ours = SimpleMultiHeadAttention::new(E, H, wq, wk, wv, wo)
                .forward(&query, &key, &value, Some(&mask))
                .unwrap();

            assert_eq!(ours.dtype(), dtype);
            assert_eq!(ours.shape(), &[N, L, E]);
            assert_allclose(&ours, &reference, Tolerance::for_dtype(dtype));
        }
    });
}

#[test]
#[should_panic(expected = "divisible")]
fn rejects_hidden_size_not_divisible_by_heads() {
    let w = array!([[1.0f32]]);
    SimpleMultiHeadAttention::new(10, 3, w.clone(), w.clone(), w.clone(), w);
}