#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
program=./build/md5_search
target=900150983cd24fb0d6963f7d28e17f72

expect_exit() {
    local expected=$1
    shift
    local actual=0
    "$program" "$@" > /dev/null 2>&1 || actual=$?
    if [[ $actual -ne $expected ]]; then
        echo "CLI: expected exit $expected, got $actual for $*" >&2
        exit 1
    fi
}

for impl in serial openmp; do
    for mode in recovery benchmark; do
        output=$("$program" --impl "$impl" --mode "$mode" --target "$target" \
                 --length 3 --charset lowercase --start 20 --count 17 --threads 1)
        [[ $output == *"Password       : abc"* ]]
        [[ $output == *"Found Index    : 28"* ]]
        count=9
        if [[ $mode == benchmark ]]; then count=17; fi
        [[ $output == *"Hashes Computed: $count"* ]]
    done
done

output=$("$program" --target 8f14e45fceea167a5a36dedd4bea2543 --impl openmp \
         --mode benchmark --charset digits --length 1 --start 7)
[[ $output == *"Candidate Count: 3"* ]]
[[ $output == *"Password       : 7"* ]]
[[ $output == *"Hashes Computed: 3"* ]]

actual=0
output=$("$program" --target "$target" --start 29 --count 17) || actual=$?
[[ $actual -eq 2 && $output == *"Result         : NOT FOUND"* ]]
[[ $output == *"Password       : N/A"* && $output == *"Found Index    : N/A"* ]]

expect_exit 0 --help
expect_exit 1
expect_exit 1 --target
expect_exit 1 --target abc
expect_exit 1 --target g00150983cd24fb0d6963f7d28e17f72
expect_exit 1 --target "$target" --length 0
expect_exit 1 --target "$target" --length 8
expect_exit 1 --target "$target" --start -1
expect_exit 1 --target "$target" --count 18446744073709551616
expect_exit 1 --target "$target" --start 17576 --count 1
expect_exit 1 --target "$target" --start 17577 --count 0
expect_exit 1 --target "$target" --charset unknown
expect_exit 1 --target "$target" --impl cuda
expect_exit 1 --target "$target" --mode unknown
expect_exit 1 --target "$target" --threads -1
expect_exit 1 --target "$target" --threads 2147483648
expect_exit 1 --target "$target" --unknown value
expect_exit 2 --target "$target" --start 17576 --count 0

targets_file=$(mktemp ./build/targets.XXXXXX)
trap 'rm -f -- "$targets_file"' EXIT
cat > "$targets_file" <<EOF
# TARGET_ID MD5_HEX
7 $target
42 4911e516e5aa21d327512e0c8b197616
4294967295 $target
EOF
for impl in serial openmp; do
    for mode in recovery benchmark; do
        output=$("$program" --impl "$impl" --targets-file "$targets_file" \
                 --length 3 --charset lowercase --start 20 --count 17 \
                 --threads 1 --mode "$mode")
        [[ $output == *"Targets Found  : 3/3"* ]]
        [[ $output == *"Target ID      : 4294967295"* ]]
        [[ $output == *"Found Index    : 28"* && $output == *"Found Index    : 29"* ]]
        count=10
        if [[ $mode == benchmark ]]; then count=17; fi
        [[ $output == *"Hashes Computed: $count"* ]]
    done
    actual=0
    output=$("$program" --impl "$impl" --targets-file "$targets_file" \
             --length 3 --start 29 --count 17 --threads 4) || actual=$?
    [[ $actual -eq 2 && $output == *"Targets Found  : 1/3"* ]]
    [[ $output == *"Result         : NOT FOUND"* && $output == *"Hashes Computed: 17"* ]]
done
expect_exit 1 --targets-file "$targets_file" --target "$target"
expect_exit 1 --target "" --targets-file "$targets_file"
expect_exit 1 --target "$target" --targets-file ""
expect_exit 1 --targets-file ""
expect_exit 1 --targets-file "$targets_file.missing"
printf '7 %s\n7 %s\n' "$target" "$target" > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
printf '4294967296 %s\n' "$target" > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
printf '7 invalid\n' > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
printf '7\n' > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
printf '7 %s extra\n' "$target" > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
printf '' > "$targets_file"
expect_exit 1 --targets-file "$targets_file"
echo "CLI tests passed"
