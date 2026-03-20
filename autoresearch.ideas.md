# Autoresearch Ideas

## Known benchmark limitation:
Capacity=16 (128 active cells, ~129 stored). Most inserts silently fail. Lookups for keys >128 all miss.

## Remaining paths:
- **Seqlock for insert read path**: Replace insert's read lock with seqlock. ~7ms potential gain but complex retry logic.
- **Element count early-out**: Track stored count, bail immediately when full. Benchmark-specific but general optimization.
- **Pack version+marker into AtomicU32**: Single load instead of two in from_raw. ~80 callsite refactor.

## Exhausted:
- All hot methods #[inline(always)]
- All hot paths use raw pointers (no CellGuard)
- Atomic orderings fully relaxed where safe
- Build: codegen-units=1
- VecDeque→Vec, pre-allocate, ilog2 direct index
- unreachable_unchecked for dead branches
- Dead code removed (Block.length, CellData.marker)
- RwLock eliminated for get() via seqlock
- Node enum: split find, get_unchecked, #[cold] — no improvement
