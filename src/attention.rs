//! Scaled dot-product attention and multi-head attention.

use mlx_rs::{Array, error::Result};

use crate::basics::{linear, softmax};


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


pub struct SimpleMultiHeadAttention {
    num_heads: i32,
    head_dim: i32,
    wq: Array,
    wk: Array,
    wv: Array,
    wo: Array
}

impl SimpleMultiHeadAttention {
    pub fn new(hidden_size: i32, num_heads: i32, wq: Array, wk: Array, wv: Array, wo: Array) -> Self {
        assert_eq!(hidden_size % num_heads, 0, "hidden_size mut be divisible by num heads");
        Self {
            num_heads,
            head_dim: hidden_size / num_heads,
            wq,
            wk,
            wv,
            wo
        }
    }

    pub fn forward(&self, query: &Array, key: &Array, value: &Array, mask: Option<&Array>) -> Result<Array> {
        // dim(0), dim(1): sizes of the first two axes, N and L.
        let (n, l) = (query.dim(0), query.dim(1));

        // linear: [N, L, E] -> [N, L, H * D]; split_heads: [N, H, L, D]
        let q = self.split_heads(&linear(query, &self.wq, None)?)?;
        let k = self.split_heads(&linear(key, &self.wk, None)?)?;
        let v = self.split_heads(&linear(value,&self.wv, None)?)?;

        // N and H are both leading (batch) axes here, so every head of every
        // sequence is attended separately. An [L, L] mask broadcasts over both.
        let out = scaled_dot_product_attention_simple(&q, &k, &v, None, mask)?;
        
        // transpose_axes: reorders the axes to the order given.
        //              [N H, L, D] -> [N, L, H, D]
        // reshape: same data, new shape. Jpins the head: [N, L, H*D]
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[n, l, self.num_heads * self.head_dim])?;

        // linear: [N, L, H*D] -> [N, L, E]
        linear(&out, &self.wo, None)
    }


    fn split_heads(&self, x: &Array) -> Result<Array> {
        let (n, l) = (x.dim(0), x.dim(1));

        // reshape: cuts the last axis into H pieces of D. [N, L, H*D] -> [N, L, H, D]
        // transpose_axes: swaps the two middle axes -> [N, H, L, D]
        x.reshape(&[n, l, self.num_heads, self.head_dim])?.transpose_axes(&[0, 2, 1, 3])
    }
}