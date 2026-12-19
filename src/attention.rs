//! Scaled dot-product attention and multi-head attention.

use mlx_rs::{Array, error::Result};

use crate::basics::softmax;


pub fn scaled_dot_product_attention_simple(query: &Array, key: &Array, value: &Array, scale: Option<f32>, mask: Option<&Array>) -> Result<Array> {
    // dim(-1): size of the last axis, as an i32. Here that is D
    let head_dim = query.dim(-1);
    let scale = scale.unwrap_or(1.0 / (head_dim as f32).sqrt());

    // from_f32: wraps one Rust f32 as a 0-dimensional (scalar) f32 array.
    // dtype(): the element type of an array (Float32, Float16, ...)
    // as_dtype: converts an array to another element type.
    let scale = Array::from_f32(scale).as_dtype(query.dtype())?;

    // swap axes(-1, -2): exchange the last two axes. [N..., L, D] -> [N...., D, L]
    // matmul: matrix product over the last two axes; leading axes are batches.
    //              [N..., L, D] * [ N..., D, L ] -> [N..., L, L]
    // mutliply: element by element the scalar is broadcast to every element
    let mut scores = query.matmul(key.swap_axes(-1, -2)?)?.multiply(&scale)?;

    if let Some(mask) = mask {
        // add: element by element. A smaller mask such as [L, L] is broadcast
        // over the leading axes of scores.
        scores = scores.add(mask)?;
    }

    // softmax over the last axis: each row of [N..., L, L] now sums to 1.
    // matmul: [N..., L, L] x [N..., L, D] -> [N..., L, D]
    softmax(&scores, -1)?.matmul(value)
}