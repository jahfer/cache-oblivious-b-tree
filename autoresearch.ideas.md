# Autoresearch Ideas

## Promising optimizations not yet tried:
- **Pack version+marker into AtomicU32**: Single atomic load instead of two. Reduces struct size.
- **RCU for index reads**: Replace RwLock with atomic pointer swap for lock-free get(). Writers clone-modify-swap.
- **Reduce Cell struct size**: Currently ~48 bytes for u64 keys. Compact to fit 2+ cells per cache line.
- **Binary search within block**: PMA gaps are at known positions. Could binary search non-empty cells.
- **Prefetch next cell**: Use _mm_prefetch/prefetch intrinsic to prefetch next cell during iteration.
- **Avoid Key enum overhead**: The Key<K> enum (Infimum/Value/Supremum) adds tag bytes. For internal-only use, could use sentinel values.
- **SIMD empty cell scanning**: Vectorized scan for empty cells in a block.
- **Profile-guided optimization (PGO)**: Compile with PGO for the benchmark workload.
- **LTO (Link-Time Optimization)**: Enable thin/fat LTO in release profile.
