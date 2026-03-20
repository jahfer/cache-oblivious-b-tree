#!/bin/bash
set -euo pipefail

# Quick syntax check
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo check --release 2>&1 | grep -E "^error" && exit 1 || true

# Build release binary with single codegen unit for maximum optimization
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --release --bin manual_benchmark 2>/dev/null

# Run 3 times and take median for stability
declare -a totals
for run in 1 2 3; do
  output=$(./target/release/manual_benchmark 2>&1)

  seq_insert=$(echo "$output" | grep "Sequential insert" | grep -oE '[0-9]+\.[0-9]+ms' | head -1 | sed 's/ms//')
  rand_insert=$(echo "$output" | grep "Random insert" | grep -oE '[0-9]+\.[0-9]+ms' | head -1 | sed 's/ms//')
  seq_lookup=$(echo "$output" | grep "Sequential lookup" | grep -oE '[0-9]+\.[0-9]+ms' | head -1 | sed 's/ms//')
  rand_lookup=$(echo "$output" | grep "Random lookup" | grep -oE '[0-9]+\.[0-9]+ms' | head -1 | sed 's/ms//')
  mixed_ops=$(echo "$output" | grep "Mixed insert/lookup" | grep -oE '[0-9]+\.[0-9]+ms' | head -1 | sed 's/ms//')

  total=$(echo "$seq_insert + $rand_insert + $seq_lookup + $rand_lookup + $mixed_ops" | bc)
  totals+=("$total")

  # Save individual metrics from last run
  last_seq_insert=$seq_insert
  last_rand_insert=$rand_insert
  last_seq_lookup=$seq_lookup
  last_rand_lookup=$rand_lookup
  last_mixed_ops=$mixed_ops
done

# Sort and pick median
IFS=$'\n' sorted=($(sort -n <<< "${totals[*]}")); unset IFS
median_idx=1
median_total=${sorted[$median_idx]}

# Find which run had the median total and use its individual metrics
# For simplicity, just report the last run's individual metrics alongside median total
echo "METRIC total_ms=$median_total"
echo "METRIC seq_insert_ms=$last_seq_insert"
echo "METRIC rand_insert_ms=$last_rand_insert"
echo "METRIC seq_lookup_ms=$last_seq_lookup"
echo "METRIC rand_lookup_ms=$last_rand_lookup"
echo "METRIC mixed_ops_ms=$last_mixed_ops"
