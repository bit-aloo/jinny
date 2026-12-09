use mlx_rs::array;

#[test]
fn matmul_runs_on_mlx() {
    let a = array!([[1.0f32, 2.0], [3.0, 4.0]]);
    let b = a.matmul(&a).unwrap();
    assert_eq!(b.as_slice::<f32>(), &[7.0, 10.0, 15.0, 22.0]);
}
