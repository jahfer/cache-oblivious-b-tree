# Plan: Wait-Free Index with ArcSwap

Replace the `RwLock<BlockIndex>` with `ArcSwap` for fully wait-free reads and writes. Writers use a single CAS attempt—if it fails, correctness is maintained via cell iteration.

## Key Insight: Stale Index Reads Are Safe

Unlike typical concurrent data structures, **stale index reads are valid** in this design:

1. During rebalance, cells move **rightward** to create gaps for insertion
2. If a reader uses a stale index, it lands in an earlier block than optimal
3. The cell iterator scans forward through sorted data
4. **The reader still finds the key** (just iterates a few extra cells)

This means readers never need to retry or block—they self-correct via iteration.

## Key Insight: Failed Index Updates Are Also Safe

The index is **advisory**, not authoritative. The source of truth is always the PMA cells:

1. Writer A and Writer B both insert concurrently
2. Both successfully write their data to PMA cells (via cell-level CAS)
3. Writer A wins the index CAS, Writer B's CAS fails
4. Reader looking for B's key uses A's index (missing B's update)
5. **Reader still finds B's key** via forward iteration from the block A's index points to

**Eventual consistency:** The next successful writer computes `with_updated_leaves()` from current PMA state, picking up all previous changes. The index converges toward accuracy over time.

## Performance Characteristics

| Property         | This Approach              | Previous RwLock            |
| ---------------- | -------------------------- | -------------------------- |
| Reader blocking  | Never (wait-free)          | Waits if writer holds lock |
| Writer blocking  | Never (wait-free)          | Waits for all readers      |
| Memory per write | O(N/log N) for index clone | O(1)                       |
| Complexity       | Simple                     | Simple                     |

The memory cost is acceptable because:

- Index is much smaller than data (~2N/log N nodes vs N cells)
- Old index versions are freed when last reader drops the Arc
- Write frequency is low relative to reads in typical workloads

## Steps

1. [ ] **Add `arc-swap = "1"` to Cargo.toml**: Add the dependency under `[dependencies]`.

2. [ ] **Change index field type** in btree_map.rs: Replace `index: Arc<RwLock<BlockIndex<K, V>>>` with:

   ```rust
   index: arc_swap::ArcSwap<BlockIndex<K, V>>,
   ```

   Update `new()` to initialize with `ArcSwap::from_pointee(raw_index)`.

3. [ ] **Update `get()` for wait-free read**: Change `self.index.read().unwrap().get(key)` to `self.index.load().get(key)`. No retry logic needed—stale reads self-correct.

4. [ ] **Add `BlockIndex::with_updated_leaves()` method**: Implement on `BlockIndex` to clone the index tree, apply the updated `min_key` values for affected leaves (and their ancestors via `propagate_key_change()`), and return a new `BlockIndex`.

5. [ ] **Update `insert()` block lookup**: Replace `self.index.read().unwrap()` with `let index_snapshot = self.index.load();` and use the snapshot for block lookup. Stale snapshot is fine—iteration handles it.

6. [ ] **Wait-free index update** in `update_index_for_affected_blocks()`:

   ```rust
   fn update_index_for_affected_blocks(&self, affected_blocks: &[Range<usize>], ...) {
       let current = self.index.load();
       let new_index = Arc::new(current.with_updated_leaves(&blocks_to_update));

       // Single CAS attempt - if it fails, don't retry
       // Correctness maintained via iteration; index is just an optimization
       let _ = self.index.compare_and_swap(&current, new_index);
   }
   ```

7. [ ] **Remove all `.read().unwrap()` and `.write().unwrap()` calls**: Search for remaining `RwLock` usage in btree_map.rs and replace with `load()` or the single-CAS pattern.

## Why Single CAS Without Retry?

This is **truly wait-free** because every operation completes in bounded steps:

- `load()` — O(1) atomic load
- `with_updated_leaves()` — O(k) where k = affected blocks (bounded per insert)
- `compare_and_swap()` — O(1) single atomic operation, no loop

**On CAS failure:**
| Scenario | Result |
|----------|--------|
| Writer A succeeds | Index reflects A's changes ✓ |
| Writer B fails (A won) | B's data is in PMA, just not indexed yet |
| Reader looks for B's key | Uses A's index, iterates forward, finds B's key ✓ |
| Next writer C succeeds | C's `with_updated_leaves()` sees current PMA state including B |

The index is an **optimization for search**, not a correctness requirement.

## Future Work (Not This PR)

- **Batched index updates**: Accumulate multiple inserts' affected blocks and publish a single index update per batch for reduced allocation overhead.
- **In-place updates with seqlock**: If memory pressure from cloning becomes an issue, switch to in-place updates with a sequence counter—readers retry only if write occurred during their traversal (still wait-free for writers, lock-free for readers).
