# NYXO 0.1.0 Benchmark Results

**Hardware**: MSYS_NT-10.0-19045, Intel64 Model 58
**OS**: Windows 10 via MSYS2
**NYXO version**: 0.1.0 (Tier 0 interpreter)
**NYXO executable**: E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe
**C++ compiler**: Not available in this environment
**Benchmark date**: 2026-12-25 17:09:19

> **Note**: C++ baseline measurements could not be collected because a C++ compiler is not available in this environment. All measurements are NYXO execution times only. To generate speed-ratio comparisons, compile C++ equivalents with -O3 (and optionally -march=native) and rerun the benchmark.

| Benchmark | Median (ns) | Min (ns) | Max (ns) | Mean (ns) | Runs |
|-----------|------------:|---------:|---------:|----------:|-----:|
| integer_arithmetic | 2316232100 | 2229043500 | 2594699500 | 2361101670 | 10 |
| function_calls | 8125864000 | 7571253100 | 8612360400 | 8117564160 | 10 |
| startup | 16413900 | 15982300 | 45989800 | 20984110 | 10 |

## Raw Timing Data

### integer_arithmetic
- **Median**: 2316232100 ns
**Min**: 2229043500 ns
**Max**: 2594699500 ns
**Mean**: 2361101670 ns
**Runs**: 10
- **Raw nanoseconds**: `2229043500,2234318800,2273183500,2294102500,2295403700,2316232100,2333123800,2477693700,2563215600,2594699500`

### function_calls
- **Median**: 8125864000 ns
**Min**: 7571253100 ns
**Max**: 8612360400 ns
**Mean**: 8117564160 ns
**Runs**: 10
- **Raw nanoseconds**: `7571253100,7840529300,7886896200,8035744400,8109773800,8125864000,8289752900,8344663700,8358803800,8612360400`

### startup
- **Median**: 16413900 ns
**Min**: 15982300 ns
**Max**: 45989800 ns
**Mean**: 20984110 ns
**Runs**: 10
- **Raw nanoseconds**: `15982300,16086700,16158000,16169100,16251800,16413900,16435000,16441500,33913000,45989800`

## Notes

- All times measured using Python `time.perf_counter_ns()` around the
  NYXO executable invocation with `nyxo run <file>`.
- Warmup runs (1) discarded; 10 measured runs retained.
- If a run produced a non-zero exit code or exception, it was discarded.
- Benchmarks run on the same hardware with no concurrent CPU-intensive
  workloads.

- **C++ comparison unavailable**: No C++ compiler was available in this
  environment. Windows package managers (winget) failed to install GCC,
  LLVM/Clang, or MSVC. All results are NYXO-only.

- Benchmarks use practical iteration counts adjusted for the interpreter's
  execution speed. Larger counts would provide more precise measurements
  but were limited by overall execution time.

> To complete this benchmark suite with C++ comparisons:
- Install a C++ compiler (MSVC, GCC, or Clang) on a Windows system
- Place equivalent .cpp implementations in benchmarks/cpp/
- Compile with `g++ -O3` or `cl /O2`
- Rerun the timing_runner.py with the C++ executable paths
- Results will include speed ratios and classified performance gaps.
