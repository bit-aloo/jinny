//! Small building blocks: softmax and linear.

use mlx_rs::{Array, error::Result};



pub fn softmax(x: &Array, axis: i32) -> Result<Array> {
    // max axis: largest value along one axis. The `true` is keep dims; the axis
    // stays with size 1 e.g [10, 10] > [10, 1], so it broadcast back below.
    let max = x.max_axis(axis, true)?;

    // subtract: element by element, with [10, 1] broadcast across each row.
    // exp: e^x for every element
    let exp = x.subtract(&max)?.exp()?;
    // sum_axis: total along one axis; keep dims again gives [10, 1].
    let sum = exp.sum_axis(axis, true)?;
    // divide: element by element; each row is divided by its own total
    exp.divide(&sum)
}


pub fn linear(x: &Array, w: &Array, bias: Option<&Array>) -> Result<Array> {
    // swap axes: w goes from [O, I] to [I, O].
    // matmul: [N..., I] x [I, O] -> [N..., O]
    let y = x.matmul(w.swap_axes(-1, -2)?)?;
    match bias {
        // add: bias [O] is broadcast over the leading axes of y [N..., O]
        Some(bias) => y.add(bias),
        None => Ok(y)
    }
}