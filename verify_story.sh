#!/bin/sh
set -eu

kernel=${QPROJ_KERNEL:-/tmp/gemm.bin}
for binary in ./run_cpu ./run_gpu; do
    if [ ! -x "$binary" ]; then
        printf 'Missing executable: %s\n' "$binary" >&2
        exit 1
    fi
done
for file in stories15M.bin tokenizer.bin "$kernel"; do
    if [ ! -s "$file" ]; then
        printf 'Missing or empty input: %s\n' "$file" >&2
        exit 1
    fi
done

out=$(mktemp -d ./verify-story.XXXXXX)
printf 'Verification logs: %s\n' "$out"
set -- stories15M.bin -t 0 -n 32 -i 'Once upon a time'

if ! ./run_cpu "$@" > "$out/cpu_story.txt" 2> "$out/cpu.log"; then
    cat "$out/cpu.log" >&2
    exit 1
fi
if ! QPROJ_VERIFY=1 QPROJ_KERNEL="$kernel" ./run_gpu "$@" \
        > "$out/gpu_story_raw.txt" 2> "$out/gpu.log"; then
    cat "$out/gpu.log" >&2
    exit 1
fi

summary=$(sed -n '/^\[qproj\] GPU launches=/p' "$out/gpu.log" | tail -n 1)
counts=$(printf '%s\n' "$summary" |
    sed -nE 's/^\[qproj\] GPU launches=([0-9]+), CPU-verified=([0-9]+)(,.*)?$/\1 \2/p')
if [ -z "$counts" ]; then
    printf 'FAIL: GPU verification summary was not found\n' >&2
    exit 1
fi
launches=${counts%% *}
verified=${counts#* }
if [ "$launches" -eq 0 ] || [ "$launches" -ne "$verified" ]; then
    printf 'FAIL: expected a positive number of GPU launches, all verified: %s\n' \
        "$summary" >&2
    exit 1
fi

# The driver library currently writes these diagnostics to stdout.
sed -E '/^[[:space:]]*gpuInit: (opening \/dev\/gpgpu|mmap OK addr=[^[:space:]]+ size=[0-9]+|buddy_init OK)[[:space:]]*$/d' \
    "$out/gpu_story_raw.txt" > "$out/gpu_story.txt"
if [ ! -s "$out/cpu_story.txt" ] || [ ! -s "$out/gpu_story.txt" ]; then
    printf 'FAIL: missing generated text\n' >&2
    exit 1
fi
if ! diff -u "$out/cpu_story.txt" "$out/gpu_story.txt"; then
    printf 'FAIL: generated text differs\n' >&2
    exit 1
fi

printf '%s\n' "$summary"
printf 'PASS: generated text matches CPU baseline\n'
cat "$out/gpu_story.txt"
