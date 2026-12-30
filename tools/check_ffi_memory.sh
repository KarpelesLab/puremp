#!/bin/sh
# Exercise optimized code paths in the C fixtures under Valgrind on Linux.
# Pass --no-default-features to check the minimal ffi configuration.
set -eu
cd "$(dirname "$0")/.."
target=${CARGO_TARGET_DIR:-target}
cargo rustc --lib --release --target-dir "$target" --features ffi "$@" --crate-type cdylib
lib="$target/release"
out="$target/ffi-memcheck"
mkdir -p "$out"
for source in tests/ffi_*.c; do
    fixture=$(basename "$source" .c)
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror "$source" -I include \
        "-L$lib" -lpuremp -lm -o "$out/$fixture"
    LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        valgrind --error-exitcode=1 --track-origins=yes --leak-check=full \
        --errors-for-leak-kinds=definite,indirect "$out/$fixture"
done
