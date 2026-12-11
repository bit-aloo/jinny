//! Small building blocks: softmax and linear.

use mlx_rs::{Array, error::Result};



pub fn softmax(x: &Array, axis: i32) -> Result<Array> {
    let max = x.max_axis(axis, true)?;
    let exp = x.subtract(&max)?.exp()?;
    let sum = exp.sum_axis(axis, true)?;
    exp.divide(&sum)
}