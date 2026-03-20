# Autoresearch Ideas

## Known benchmark limitation:
The manual_benchmark creates trees with capacity=16 (PMA of 256 cells, 128 active). For 1M elements, only ~128 are actually stored. Most insert attempts scan the full active range without finding a slot and bail out. Lookups for keys beyond ~128 always miss. This means the benchmark primarily measures scan efficiency over a small, fully-packed PMA.

## Remaining optimization paths (diminishing returns likely):
- **RCU for index reads**: Replace RwLock with atomic pointer swap. get() loads pointer without lock. Big refactor.
- **Pack version+marker into AtomicU32**: Fewer struct fields, one less load. ~80 callsite changes.
- **Reduce move_dest to AtomicI32**: Save 4 bytes per Cell. ~80 callsite changes.
- **Separate key-only index nodes**: Split Node into key array + block pointer array for better cache density in find().
- **Early-out for full PMA**: Track element count to bail immediately when PMA is full. Only helps capacity-16 benchmark, not general case.

## Exhausted paths (no more gains expected):
- All atomic ordering relaxations have been applied where safe
- All hot methods have #[inline(always)]
- All hot paths use raw pointers instead of CellGuard
- Build flags (codegen-units=1) applied
- LTO: no improvement beyond codegen-units=1
- CellGuard struct size optimization: lazy move_dest didn't help
- Key enum optimizations: no measurable impact for primitive keys
