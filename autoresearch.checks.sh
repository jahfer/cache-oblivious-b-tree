#!/bin/bash
set -euo pipefail
cargo test 2>&1 | tail -5
