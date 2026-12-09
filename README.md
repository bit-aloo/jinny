# llm-lab

LLM inference built up step by step in Rust on [MLX](https://github.com/ml-explore/mlx),
with a book that explains each step.

## Setup

Needs an Apple Silicon Mac and Rust 1.88 or newer.

The MLX bindings link against a prebuilt MLX 0.32.4, so full Xcode is not required.
Unpack the `mlx-metal` 0.32.4 wheel, keep its `include/`, `lib/` and `share/`
directories under one prefix, and point Cargo at it in `~/.cargo/config.toml`:

```toml
[env]
MLX_SYS_PREBUILT = "/absolute/path/to/prefix"

[target.aarch64-apple-darwin]
rustflags = ["-C", "link-arg=-Wl,-rpath,/absolute/path/to/prefix/lib"]
```

## Commands

```sh
cargo test            # run the tests
mdbook serve book     # preview the book
```
