# Autoresearch: Cache-Oblivious B-Tree Performance Optimization

## Objective
Optimize the cache-oblivious B-tree implementation for maximum throughput on core operations:
sequential insert, random insert, sequential lookup, random lookup, and mixed workloads.
The workload uses 1M elements (u64 keys and usize values) and measures total wall-clock time
across all operations.

### Architecture Overview
- **BTreeMap**: Main map interface with `get()` and `insert()` operations.
- **PackedMemoryArray (PMA)**: Underlying gapped array storage with density-based rebalancing.
  - 4x allocated capacity (double-exponential sizing), 1/4 buffer on each side, 1/2 active.
  - Density thresholds at each tree level trigger rebalancing.
- **BlockSearchTree**: van Emde Boas (vEB) layout implicit binary search tree for O(log N) block lookup.
  - Precomputed subtree sizes for O(log log N) child navigation.
  - Leaf nodes map to PMA blocks (slot_size = log2(requested_capacity)).
- **Cell**: Lock-free cell with version-based seqlock and CAS markers (Empty/Move/Inserting/Deleting).
- **CellIterator**: Raw pointer-based iteration over PMA cells.

### Key Hot Paths
1. **`get()`**: BlockSearchTree::find → CellIterator scan within block → version-validated read
2. **`insert()`**: BlockSearchTree::find → CellIterator scan → CAS marker → write → version bump
   - May trigger `rebalance()` if no empty cell found → even-spread redistribution
3. **`rebalance()`**: Density scan → collect cells → even-spread → CAS Move markers → copy data

## Metrics
- **Primary**: `total_ms` (ms, lower is better) — sum of all benchmark operation times
- **Secondary**:
  - `seq_insert_ms` — sequential insert time (1M elements)
  - `rand_insert_ms` — random insert time (1M elements)
  - `seq_lookup_ms` — sequential lookup time (1M elements)
  - `rand_lookup_ms` — random lookup time (1M elements)
  - `mixed_ops_ms` — mixed insert/lookup time (1M operations)

## How to Run
`./autoresearch.sh` — builds release, runs benchmark, outputs `METRIC name=value` lines.

## Files in Scope
- `src/cache_oblivious/btree_map.rs` — Main BTreeMap, BlockIndex, BlockSearchTree, insert/get/rebalance logic (~1400 lines)
- `src/cache_oblivious/cell.rs` — Cell, CellGuard, CellIterator, lock-free protocol (~500 lines)
- `src/cache_oblivious/packed_memory_array.rs` — PMA allocation, density config, active range (~200 lines)
- `src/cache_oblivious/mod.rs` — module re-exports
- `src/lib.rs` — crate root, jemalloc global allocator, integration tests
- `src/manual_benchmark.rs` — manual benchmark binary (basis for autoresearch.sh)

## Off Limits
- `Cargo.toml` — do not add/remove dependencies
- `benches/` — criterion benchmarks, not used for autoresearch
- `.github/`, `.vscode/`, `plans/` — project metadata

## Constraints
- All `cargo test` must pass (130 tests + 1 doc test)
- No new dependencies
- **Must maintain cache-oblivious design** (vEB layout, PMA with density invariants)
- **Must maintain lock-free / wait-free concurrent safety guarantees**
- The seqlock protocol and CAS marker protocol must remain correct
- PMA density invariants must be preserved

## What's Been Tried
### Wins (total -78% from 438ms → ~98ms)
1. **SeqCst→Acquire in from_raw** + **lazy move_dest load** (-1.9%): Reduced atomic ordering cost and skipped unnecessary move_dest load for non-Move cells.
2. **Remove Box<dyn Error> from from_raw/update_marker_state** (-7.2%): Eliminated heap allocation on error paths. Huge impact on lookups (-19%).
3. **Remove OnceCell from CellGuard** (-5.8%): cache() returns owned data directly, eliminating double-clone.
4. **compare_key() + clone_value()** (-1.8%): Avoid cloning key+value for non-matching cells in get().
5. **compare_key() in insert path** (-0.7%): Same optimization for insert scan.
6. **Integer density checks** (-4.4%): Replace Rational::new() GCD computation with cross-multiplication in rebalance hot loop.
7. **Avoid Key clone in find()** (neutral): Compare by reference in vEB tree traversal.
8. **Make from_raw infallible** (-22.2%): Remove version re-read from from_raw. Validation deferred to compare_key/clone_value. Saves 1 atomic load + branch per cell.
9. **Skip marker+version load for empty cells** (-0.9%): Zero atomic ops per empty cell.
10. **Raw-pointer get() fast path** (-1.8%): Bypass CellGuard for common path in get().
11. **Stack-allocate affected_blocks** (-8.2%): Replace Vec with MaybeUninit array. rand_insert -39.5%.
12. **Skip write lock when min_key unchanged** (-3.4%): Avoids write lock acquisition for most inserts.
13. **#[inline] / #[inline(always)] on all hot-path methods** (-38.4% + -1.2%): VebNavigator, BlockSearchTree, CellGuard methods. Compiler couldn't inline across module boundaries without hints.
14. **CODEGEN_UNITS=1** (-0.6%): Whole-program optimization via environment variable.
15. **Relaxed ordering for from_raw loads** (-3.1%): Version/marker loads can be Relaxed since compare_key/clone_value do Acquire validation.
16. **Remove dead marker field from CellData** (cleanup): Removed unused Marker construction from cache().

17. **Deferred marker check in get()** (-3.6%): Compare key FIRST, only check marker state on Equal/Greater. Non-matching cells skip the Acquire atomic load.
18. **Raw-pointer insert scan** (-11.9%): Same optimization as get() — bypass CellGuard for empty/non-matching cells.
19. **Raw-pointer density scan in rebalance** (marginal): Bypass CellGuard for is_empty check during density scan.
20. **VecDeque→Vec in rebalance** (-3.5%): Replaced push_front ring buffer with push + reverse iterate.
21. **Vec::with_capacity(128) for rebalance** (-2.0%): Pre-allocate to avoid reallocation during density scan.
22. **ilog2 direct index + get_unchecked for density threshold** (-2.3%): Eliminates O(8) linear scan.
23. **unreachable_unchecked for Infimum branch** (-1.4%): Eliminates dead code path in find() match.
24. **Remove unused length field from Block** (cleanup): Dead code, saves 8 bytes per node.
25. **Wait-free seqlock for get()** (-2.1%): Bypass RwLock entirely for reads via raw pointer + version validation.
26. **Seqlock bypass for insert's index read** (-4.5%): Same seqlock pattern for insert's find() call.
27. **Seqlock bypass for update_index read** (consistency): All read paths now use seqlock.
28. **Relaxed ordering for seqlock v2** (-1.2%): v2 re-read is validation-only, no data dependency.

### Dead Ends
- VecDeque→Vec in rebalance: no improvement.
- Direct ilog2 density lookup: no improvement.
- Stack-allocate blocks_to_update: no improvement.
- Relax marker_state stores: no improvement on ARM.
- Precompute min_key comparison: made seq_insert worse.
- Simplify CellIterator: made things worse.
- LTO (thin/fat): no improvement beyond codegen-units=1.
- #[repr(C)] on Cell: no improvement.
- target-cpu=native: no improvement.
- Skip index update via inserted key comparison: regression due to cross-block scan.
- Track found_smaller_key: same cross-block issue.
- Separate find_block() for get: no improvement (Key::from already cheap).
- Remove Greater-arm marker check: within noise.
