# Autoresearch Ideas

## Promising optimizations not yet tried:
- **Pack version+marker into AtomicU32**: Single atomic load instead of two separate fields. Saves ~4 bytes per Cell and one load in filled-cell from_raw path.
- **RCU for index reads**: Replace RwLock with atomic pointer swap for lock-free get(). Insert path does: read-copy-update-swap. get() just loads pointer + reads index. Eliminates RwLock entirely.
- **Reduce Cell struct size via AtomicI32 move_dest**: Currently AtomicIsize = 8 bytes. For PMA sizes < 2B cells, i32 is sufficient. Saves 4 bytes per cell → better cache line packing.
- **Avoid Key enum overhead in find()**: The Key<K> enum used in Node::Internal/Leaf has Infimum/Value/Supremum variants. Could use Option<K> with None=Supremum for internal nodes since Infimum is never used at runtime.
- **LTO via RUSTFLAGS**: `-C lto=thin` for cross-crate inlining.
- **Specialize insert for no-rebalance case**: Most inserts find an empty cell quickly. Inline the common path and outline the rebalance path.

## Tried and stale (remove):
- ~~Binary search within block~~: PMA gaps make this impractical without extra metadata.
- ~~Prefetch next cell~~: ARM prefetch intrinsics are nightly-only.
- ~~SIMD empty cell scanning~~: Requires nightly features and complex alignment handling.
- ~~PGO~~: Not practical in autoresearch loop.
- ~~LTO via Cargo.toml~~: Cargo.toml is off-limits.
