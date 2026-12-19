# Multi-head attention

One attention pass gives each position a single set of weights. Multi-head
attention runs `H` attentions side by side, each on its own slice of the
vector, and joins the results.

A token vector has `E` numbers, split into `H` heads of `D = E / H` numbers
each. The layer has four weights: three project the inputs into queries, keys
and values, and one mixes the heads' outputs.

## Shapes

| Step | Shape |
|---|---|
| inputs | `N x L x E` |
| after the Q, K and V projections | `N x L x (H*D)` |
| reshape: cut the last axis into heads | `N x L x H x D` |
| transpose: heads in front of positions | `N x H x L x D` |
| attention | `N x H x L x D` |
| transpose back | `N x L x H x D` |
| reshape: join the heads | `N x L x (H*D)` |
| output projection | `N x L x E` |

Attention works on the last two axes, so they must be `L x D`. The transpose
puts them there, and `N` and `H` both become batch axes.

## A worked example

Two tokens, `E = 2` and `H = 2`, so each head gets one number. All four weights
are the identity, so head 0 sees only the first column and head 1 only the
second.

| | Token 0 | Token 1 |
|---|---|---|
| input | `[1, 0]` | `[0, 2]` |
| head 0 output | 0.731 | 0.5 |
| head 1 output | 1.0 | 1.964 |
| joined | `[0.731, 1.0]` | `[0.5, 1.964]` |

## The code

```rust
pub fn forward(
    &self,
    query: &Array,
    key: &Array,
    value: &Array,
    mask: Option<&Array>,
) -> Result<Array> {
    let (n, l) = (query.dim(0), query.dim(1));

    let q = self.split_heads(&linear(query, &self.wq, None)?)?;
    let k = self.split_heads(&linear(key, &self.wk, None)?)?;
    let v = self.split_heads(&linear(value, &self.wv, None)?)?;

    let out = scaled_dot_product_attention_simple(&q, &k, &v, None, mask)?;

    let out = out
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[n, l, self.num_heads * self.head_dim])?;
    linear(&out, &self.wo, None)
}

fn split_heads(&self, x: &Array) -> Result<Array> {
    let (n, l) = (x.dim(0), x.dim(1));
    x.reshape(&[n, l, self.num_heads, self.head_dim])?
        .transpose_axes(&[0, 2, 1, 3])
}
```

## Forgetting the transpose

Without the two transposes the shapes still line up in the small example, and
nothing errors: the numbers are just wrong, because attention is mixing heads
instead of positions. In the larger test the `L x L` mask no longer fits the
scores, and MLX reports a shape error. Only a comparison against a known answer
catches the first case.

## Reading

- [Notes on implementing attention](https://eli.thegreenplace.net/2025/notes-on-implementing-attention/)
  by Eli Bendersky: the multi-head section covers the same reshape and
  transpose.
- [Transformers from scratch](https://peterbloem.nl/blog/transformers) by Peter
  Bloem: why there are several heads, and why several narrow heads cost the
  same as one wide one.
