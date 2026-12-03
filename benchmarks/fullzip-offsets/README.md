# Full-zip offsets prototype

This experiment measures the cost of normalizing page offsets when a variable-width full-zip page is read in several batches. It covers FSST, LZ4, and Zstd. The default decoder normalizes offsets. Set `LANCE_6027_TRIAL=1` to enable page-relative offsets for eligible decompressors. The file examples switch modes within a single process.

The following commands rebuild the text fixtures from the Lance revision used in [issue #6027](https://github.com/lance-format/lance/issues/6027). Run them from the repository root on Linux. The examples use `/tmp/lance-6027-results/fsst` for their inputs.

```sh
python3 benchmarks/fullzip-offsets/extract_text.py
cargo build --locked --profile release-with-debug -p lance-file --example fsst6027 --example disk6027
for corpus in guide rustdoc; do
  for bits in 32 64; do
    target/release-with-debug/examples/fsst6027 prepare "$corpus" "$bits"
  done
done
```

Each prepare call writes one Lance 2.2 file with default settings, checks for active FSST, and compares every row from both decoders with the source text. For a correctness check with nulls and empty strings, use `edge` as the corpus.

The commands below reproduce one paired group on a machine with the `performance` power profile available. The disk example reads from file open to the last batch and reports the file's page-cache residency and the process's storage read count. Group numbers vary batch order. Use `ab` to compare decoders and `aa` to estimate variation between identical decoders.

```sh
(
  set -e
  prior_profile=$(powerprofilesctl get)
  trap 'powerprofilesctl set "$prior_profile"' EXIT
  trap 'exit 130' INT TERM HUP
  powerprofilesctl set performance
  powerprofilesctl get
  cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference /sys/firmware/acpi/platform_profile
  export LANCE_CPU_THREADS=1 TOKIO_WORKER_THREADS=1
  target/release-with-debug/examples/fsst6027 run rustdoc 64 0 ab
  target/release-with-debug/examples/disk6027 rustdoc 64 0 ab 8
)
```

Build the same targets with `--features lance-file/issue6027_profile` to count copies separately from timing. The synthetic in-memory example in `lance-encoding` accepts a codec, offset width, row count, value width, repetition count, and comma-separated batch sizes, in that order.
