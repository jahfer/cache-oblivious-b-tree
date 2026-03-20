# Autoresearch Ideas — Final State

## Status: Optimization plateau reached
After 73 experiments across 10 sessions, the total metric is stable at ~98ms (±2ms noise).
This is a **78% improvement** from the 438ms baseline — from ~88ns/op to ~20ns/op.

## Why further gains are unlikely with current constraints:
- Per-operation cost is ~20ns (2 seqlock atomics + 6 vEB node reads + 4 cell scans)
- Theoretical floor is ~12ns (pure L1 memory access latency for the same access count)
- Remaining gap (~8ns) is branch prediction, instruction decode, loop overhead
- All hot paths already: raw pointers, #[inline(always)], Relaxed atomics, no heap alloc
- RwLock fully bypassed via seqlock for all read paths
- Compiler has codegen-units=1 for whole-program optimization

## Would require architectural redesign (out of scope):
- **Restructure Node enum into SoA layout**: Separate key array from block pointers for find() cache density. ~2KB working set already fits L1 though.
- **Grow the PMA dynamically**: Current capacity=16 benchmark stores only 129 elements. A growable PMA would exercise different hot paths.
- **SIMD cell scanning**: Nightly-only on ARM; would need aligned cell layout.
