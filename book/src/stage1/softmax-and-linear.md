# Softmax and linear

## Softmax

Softmax turns a row of scores into weights that are positive and sum to 1:
exponentiate every value, then divide by the total.

| | 1 | 2 | 3 | sum |
|---|---|---|---|---|
| `exp(x)` | 2.718 | 7.389 | 20.086 | 30.193 |
| divided by the sum | 0.090 | 0.245 | 0.665 | 1.0 |

Done this way it overflows. In f32 the result is NaN once an input reaches 89,
and in f16 once it reaches 12. The fix is to subtract the row's largest value
first. The answer is the same, because the common factor cancels in the
division, and the largest exponent becomes `exp(0) = 1`.

```rust
pub fn softmax(x: &Array, axis: i32) -> Result<Array> {
    let max = x.max_axis(axis, true)?;
    let exp = x.subtract(&max)?.exp()?;
    let sum = exp.sum_axis(axis, true)?;
    exp.divide(&sum)
}
```

The `true` keeps the reduced axis with size 1. A `[10, 10]` input gives a
`[10, 1]` maximum, which broadcasts back across each row.

## Linear

A linear layer turns `I` numbers into `O` numbers. Each output is a weighted
sum of all the inputs, plus an optional bias. Row `j` of the weight holds the
weights for output `j`, so the weight has shape `O x I`.

With `x = [1, 2, 3]`, rows `[1, 0, -1]` and `[2, 1, 0]`, and bias
`[0.5, -0.5]`, the sums are `-2` and `4`, and the output is `[-1.5, 3.5]`.

```rust
pub fn linear(x: &Array, w: &Array, bias: Option<&Array>) -> Result<Array> {
    let y = x.matmul(w.swap_axes(-1, -2)?)?;
    match bias {
        Some(bias) => y.add(bias),
        None => Ok(y),
    }
}
```

The weight is transposed because `x` is `N.. x I` and the weight is `O x I`.
Swapping its axes to `I x O` makes the product `N.. x O`. Leading dimensions of
`x` pass straight through.

## Reading

- [The softmax function](https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/)
  by Eli Bendersky: read up to the section on numerical stability. The
  derivative half is for training, which we do not do.
- [PyTorch's `nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html):
  the `O x I` weight layout and the formula in one place.
- [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)
  by 3Blue1Brown: a layer shown as a matrix times a vector.
