# Scaled dot-product attention

Each position in a sequence has a query, a key and a value. For every position,
attention does three things:

1. Score: take the dot product of its query with every key.
2. Normalise: softmax the scores into weights that sum to 1.
3. Mix: the output is the weighted average of the values.

`output = softmax(Q * K^T * scale + mask) * V`

## Shapes

`L` is the sequence length and `D` is the size of each vector.

| Step | Shape |
|---|---|
| `Q`, `K`, `V` | `N.. x L x D` |
| `K` with its last two axes swapped | `N.. x D x L` |
| scores | `N.. x L x L` |
| weights, after softmax over the last axis | `N.. x L x L` |
| output | `N.. x L x D` |

Row `i` of the scores is query `i` against every key.

## A worked example

Two positions with `D = 4`, so the default scale is `1 / sqrt(4) = 0.5`.

| | Position 0 | Position 1 |
|---|---|---|
| query and key | `[2, 0, 0, 0]` | `[0, 2, 0, 0]` |
| value | `[1, 2, 3, 4]` | `[5, 6, 7, 8]` |

The scaled scores are `[[2, 0], [0, 2]]` and the weights are
`[[0.881, 0.119], [0.119, 0.881]]`. Position 0 comes out as
`[1.477, 2.477, 3.477, 4.477]`: mostly its own value, with a little of the
other.

## Scale and mask

A dot product of two `D`-long vectors grows with `D`. Without the `1 / sqrt(D)`
factor, large scores push softmax into putting almost all the weight on one
position.

The mask is added to the scores before softmax. A value of `-inf` gives that
position a weight of zero. With the mask `[[0, -inf], [0, 0]]`, position 0 no
longer sees position 1, and its output is exactly `[1, 2, 3, 4]`.

## The code

```rust
pub fn scaled_dot_product_attention_simple(
    query: &Array,
    key: &Array,
    value: &Array,
    scale: Option<f32>,
    mask: Option<&Array>,
) -> Result<Array> {
    let head_dim = query.dim(-1);
    let scale = scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
    let scale = Array::from_f32(scale).as_dtype(query.dtype())?;

    let mut scores = query.matmul(key.swap_axes(-1, -2)?)?.multiply(&scale)?;
    if let Some(mask) = mask {
        scores = scores.add(mask)?;
    }
    softmax(&scores, -1)?.matmul(value)
}
```

The scale is converted to the input's dtype on purpose. A 16-bit array times a
32-bit scalar comes out 32-bit, so without that line a 16-bit input would
silently produce a 32-bit output.

## Reading

- [Attention in transformers](https://www.3blue1brown.com/lessons/attention) by
  3Blue1Brown: the best picture of what queries, keys and values are doing.
- [Stanford CME295, lecture 1](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3318s),
  from 55:18 to 1:09:35: attention and query, key, value in a more formal
  framing.
- [Notes on implementing attention](https://eli.thegreenplace.net/2025/notes-on-implementing-attention/)
  by Eli Bendersky: the same shapes worked through in NumPy.
- [GPT in 60 lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/) by Jay
  Mody: a whole forward pass in plain array operations, useful all through
  this stage.
- Classics, if you want more:
  [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
  and [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/).
