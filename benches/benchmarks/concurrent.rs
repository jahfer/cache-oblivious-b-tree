use cache_oblivious_b_tree::BTreeMap as COBTreeMap;
use criterion::{criterion_group, BenchmarkId, Criterion, Throughput};
use crossbeam_skiplist::SkipMap;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

/// Dataset sizes to test
const SIZES: &[usize] = &[1_000, 5_000, 10_000];

/// Thread counts to test contention scaling
const THREAD_COUNTS: &[usize] = &[1, 2, 4, 8, 16];

/// Simple LCG for deterministic "random" access patterns
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_usize(&mut self, max: usize) -> usize {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.state >> 33) as usize) % max
    }
}

// ============================================================================
// Concurrent Read Benchmarks
// ============================================================================

/// Benchmark concurrent read-only workload across different thread counts.
/// Pre-populates the data structure, then hammers it with concurrent reads.
fn bench_concurrent_reads(c: &mut Criterion) {
    let mut group = c.benchmark_group("Concurrent Reads");
    let size = 5_000usize;
    let ops_per_thread = 10_000usize;

    for &num_threads in THREAD_COUNTS {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree (wait-free) ---
        group.bench_with_input(
            BenchmarkId::new("COBTree", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(COBTreeMap::new(size));
                // Pre-populate
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(42 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size);
                                    black_box(map.get(&key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(Mutex::new(BTreeMap::new()));
                {
                    let mut m = map.lock().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(42 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size);
                                    let m = map.lock().unwrap();
                                    black_box(m.get(&key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- RwLock<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("RwLock<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(RwLock::new(BTreeMap::new()));
                {
                    let mut m = map.write().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(42 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size);
                                    let m = map.read().unwrap();
                                    black_box(m.get(&key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- crossbeam-skiplist ---
        group.bench_with_input(
            BenchmarkId::new("SkipMap", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(SkipMap::new());
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(42 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size);
                                    black_box(map.get(&key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );
    }

    group.finish();
}

// ============================================================================
// Concurrent Write Benchmarks
// ============================================================================

/// Benchmark concurrent write-only workload across different thread counts.
/// Each thread inserts unique keys to avoid overwrites.
fn bench_concurrent_writes(c: &mut Criterion) {
    let mut group = c.benchmark_group("Concurrent Writes");
    let ops_per_thread = 2_000usize;

    for &num_threads in THREAD_COUNTS {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree (wait-free) ---
        group.bench_with_input(
            BenchmarkId::new("COBTree", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter(|| {
                    let map = Arc::new(COBTreeMap::new(total_ops));
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let base = t * ops_per_thread;
                                for i in 0..ops_per_thread {
                                    let key = base + i;
                                    map.insert(key, black_box(key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                    black_box(&map);
                })
            },
        );

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter(|| {
                    let map = Arc::new(Mutex::new(BTreeMap::new()));
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let base = t * ops_per_thread;
                                for i in 0..ops_per_thread {
                                    let key = base + i;
                                    let mut m = map.lock().unwrap();
                                    m.insert(key, black_box(key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                    black_box(&map);
                })
            },
        );

        // --- RwLock<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("RwLock<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter(|| {
                    let map = Arc::new(RwLock::new(BTreeMap::new()));
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let base = t * ops_per_thread;
                                for i in 0..ops_per_thread {
                                    let key = base + i;
                                    let mut m = map.write().unwrap();
                                    m.insert(key, black_box(key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                    black_box(&map);
                })
            },
        );

        // --- crossbeam-skiplist ---
        group.bench_with_input(
            BenchmarkId::new("SkipMap", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter(|| {
                    let map = Arc::new(SkipMap::new());
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let base = t * ops_per_thread;
                                for i in 0..ops_per_thread {
                                    let key = base + i;
                                    map.insert(key, black_box(key));
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                    black_box(&map);
                })
            },
        );
    }

    group.finish();
}

// ============================================================================
// Concurrent Mixed Workloads
// ============================================================================

/// Benchmark mixed read/write workload (80% reads, 20% writes) with contention.
/// This is the most realistic benchmark for typical concurrent map usage.
fn bench_concurrent_mixed_80r_20w(c: &mut Criterion) {
    let mut group = c.benchmark_group("Concurrent Mixed (80R/20W)");
    let size = 5_000usize;
    let ops_per_thread = 5_000usize;

    for &num_threads in THREAD_COUNTS {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree (wait-free) ---
        group.bench_with_input(
            BenchmarkId::new("COBTree", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(COBTreeMap::new(size * 2));
                // Pre-populate
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(999 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 2);
                                    if rng.next_usize(100) < 80 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(Mutex::new(BTreeMap::new()));
                {
                    let mut m = map.lock().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(999 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 2);
                                    let mut m = map.lock().unwrap();
                                    if rng.next_usize(100) < 80 {
                                        black_box(m.get(&key));
                                    } else {
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- RwLock<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("RwLock<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(RwLock::new(BTreeMap::new()));
                {
                    let mut m = map.write().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(999 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 2);
                                    if rng.next_usize(100) < 80 {
                                        let m = map.read().unwrap();
                                        black_box(m.get(&key));
                                    } else {
                                        let mut m = map.write().unwrap();
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- crossbeam-skiplist ---
        group.bench_with_input(
            BenchmarkId::new("SkipMap", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(SkipMap::new());
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(999 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 2);
                                    if rng.next_usize(100) < 80 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );
    }

    group.finish();
}

/// Benchmark write-heavy mixed workload (20% reads, 80% writes).
/// Stress tests write contention which is typically the bottleneck.
fn bench_concurrent_mixed_20r_80w(c: &mut Criterion) {
    let mut group = c.benchmark_group("Concurrent Mixed (20R/80W)");
    let size = 5_000usize;
    let ops_per_thread = 2_000usize;

    for &num_threads in THREAD_COUNTS {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree (wait-free) ---
        group.bench_with_input(
            BenchmarkId::new("COBTree", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(COBTreeMap::new(size * 3));
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(777 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 3);
                                    if rng.next_usize(100) < 20 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(Mutex::new(BTreeMap::new()));
                {
                    let mut m = map.lock().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(777 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 3);
                                    let mut m = map.lock().unwrap();
                                    if rng.next_usize(100) < 20 {
                                        black_box(m.get(&key));
                                    } else {
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- RwLock<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("RwLock<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(RwLock::new(BTreeMap::new()));
                {
                    let mut m = map.write().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(777 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 3);
                                    if rng.next_usize(100) < 20 {
                                        let m = map.read().unwrap();
                                        black_box(m.get(&key));
                                    } else {
                                        let mut m = map.write().unwrap();
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- crossbeam-skiplist ---
        group.bench_with_input(
            BenchmarkId::new("SkipMap", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(SkipMap::new());
                for i in 0..size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(777 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size * 3);
                                    if rng.next_usize(100) < 20 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );
    }

    group.finish();
}

// ============================================================================
// Contention Hotspot Benchmarks
// ============================================================================

/// Benchmark contention on a small hotspot of keys.
/// All threads compete for the same small set of keys - worst case for locking.
fn bench_contention_hotspot(c: &mut Criterion) {
    let mut group = c.benchmark_group("Contention Hotspot");
    let hotspot_size = 100usize; // Small number of keys = high contention
    let ops_per_thread = 5_000usize;

    for &num_threads in THREAD_COUNTS {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree (wait-free) ---
        group.bench_with_input(
            BenchmarkId::new("COBTree", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(COBTreeMap::new(hotspot_size * 2));
                for i in 0..hotspot_size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(123 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(hotspot_size);
                                    if rng.next_usize(100) < 50 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(Mutex::new(BTreeMap::new()));
                {
                    let mut m = map.lock().unwrap();
                    for i in 0..hotspot_size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(123 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(hotspot_size);
                                    let mut m = map.lock().unwrap();
                                    if rng.next_usize(100) < 50 {
                                        black_box(m.get(&key));
                                    } else {
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- RwLock<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("RwLock<BTreeMap>", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(RwLock::new(BTreeMap::new()));
                {
                    let mut m = map.write().unwrap();
                    for i in 0..hotspot_size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(123 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(hotspot_size);
                                    if rng.next_usize(100) < 50 {
                                        let m = map.read().unwrap();
                                        black_box(m.get(&key));
                                    } else {
                                        let mut m = map.write().unwrap();
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- crossbeam-skiplist ---
        group.bench_with_input(
            BenchmarkId::new("SkipMap", num_threads),
            &num_threads,
            |b, &num_threads| {
                let map = Arc::new(SkipMap::new());
                for i in 0..hotspot_size {
                    map.insert(i, i);
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(123 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(hotspot_size);
                                    if rng.next_usize(100) < 50 {
                                        black_box(map.get(&key));
                                    } else {
                                        map.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );
    }

    group.finish();
}

// ============================================================================
// Scalability Benchmarks
// ============================================================================

/// Benchmark throughput scaling with dataset size under fixed thread count.
/// Tests how well each structure handles larger datasets concurrently.
fn bench_size_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("Size Scaling (8 threads)");
    let num_threads = 8usize;
    let ops_per_thread = 5_000usize;

    for &size in SIZES {
        let total_ops = ops_per_thread * num_threads;
        group.throughput(Throughput::Elements(total_ops as u64));

        // --- COBTree ---
        group.bench_with_input(BenchmarkId::new("COBTree", size), &size, |b, &size| {
            let map = Arc::new(COBTreeMap::new(size));
            for i in 0..size {
                map.insert(i, i);
            }

            b.iter(|| {
                let handles: Vec<_> = (0..num_threads)
                    .map(|t| {
                        let map = Arc::clone(&map);
                        thread::spawn(move || {
                            let mut rng = SimpleRng::new(42 + t as u64);
                            for _ in 0..ops_per_thread {
                                let key = rng.next_usize(size);
                                if rng.next_usize(100) < 80 {
                                    black_box(map.get(&key));
                                } else {
                                    map.insert(key, black_box(key));
                                }
                            }
                        })
                    })
                    .collect();

                for h in handles {
                    h.join().unwrap();
                }
            })
        });

        // --- Mutex<BTreeMap> ---
        group.bench_with_input(
            BenchmarkId::new("Mutex<BTreeMap>", size),
            &size,
            |b, &size| {
                let map = Arc::new(Mutex::new(BTreeMap::new()));
                {
                    let mut m = map.lock().unwrap();
                    for i in 0..size {
                        m.insert(i, i);
                    }
                }

                b.iter(|| {
                    let handles: Vec<_> = (0..num_threads)
                        .map(|t| {
                            let map = Arc::clone(&map);
                            thread::spawn(move || {
                                let mut rng = SimpleRng::new(42 + t as u64);
                                for _ in 0..ops_per_thread {
                                    let key = rng.next_usize(size);
                                    let mut m = map.lock().unwrap();
                                    if rng.next_usize(100) < 80 {
                                        black_box(m.get(&key));
                                    } else {
                                        m.insert(key, black_box(key));
                                    }
                                }
                            })
                        })
                        .collect();

                    for h in handles {
                        h.join().unwrap();
                    }
                })
            },
        );

        // --- SkipMap ---
        group.bench_with_input(BenchmarkId::new("SkipMap", size), &size, |b, &size| {
            let map = Arc::new(SkipMap::new());
            for i in 0..size {
                map.insert(i, i);
            }

            b.iter(|| {
                let handles: Vec<_> = (0..num_threads)
                    .map(|t| {
                        let map = Arc::clone(&map);
                        thread::spawn(move || {
                            let mut rng = SimpleRng::new(42 + t as u64);
                            for _ in 0..ops_per_thread {
                                let key = rng.next_usize(size);
                                if rng.next_usize(100) < 80 {
                                    black_box(map.get(&key));
                                } else {
                                    map.insert(key, black_box(key));
                                }
                            }
                        })
                    })
                    .collect();

                for h in handles {
                    h.join().unwrap();
                }
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_concurrent_reads,
    bench_concurrent_writes,
    bench_concurrent_mixed_80r_20w,
    bench_concurrent_mixed_20r_80w,
    bench_contention_hotspot,
    bench_size_scaling,
);
