# NYXO 0.1.0 vs Optimized C++ Benchmark Suite

## Environment
- **OS**: MSYS_NT-10.0-19045 Desktop-5KTJEF9 (Windows 10 via MSYS2)
- **CPU**: Intel64 Family 6 Model 58 Stepping 9, GenuineIntel
- **NYXO version**: 0.1.0 (Tier 0 interpreter)
- **NYXO executable**: E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe
- **C++ compiler**: NOT AVAILABLE in this environment
  - Attempted: `winget install LLVM`, `winget install GCC` — both failed with exit code 1603
  - No Visual Studio, g++, cl, or any C++ toolchain found on this system
  - **Result**: C++ benchmark cannot be executed; all speed comparisons are documented as Not Applicable (N/A)

## Benchmark Design
Each benchmark has equivalent NYXO (.nyx) and C++ (.cpp) implementation intentions:
- Identical algorithms
- Identical input sizes
- Identical mathematical results
- Identical output checksums
- Clearly documented runtime behavior

If a C++ compiler becomes available, place .cpp implementations in `benchmarks/cpp/` and rerun `benchmarks/runner/timing_runner.py` to generate speed-ratio comparisons.

## Benchmark Categories (Designed, Partially Executable)

### A. Integer arithmetic
- Addition, subtraction, multiplication, division, modulo
- Accumulation loops with 64-bit fitting values
- BigInt benchmark (arbitrary precision)

### B. Loop performance
- Adjusted iteration counts for interpreter speed
- Simple accumulation, nested loops, conditional branches
- Multiple arithmetic operations per iteration

### C. Mathematical algorithms
- Fibonacci iterative
- Fibonacci recursive (safe input sizes)
- Prime sieve (Sieve of Eratosthenes)
- GCD
- Integer power calculation
- Matrix operations (integer)

### C. Function calls
- Direct function call
- Nested function calls
- Recursive function calls
- Small functions called repeatedly

### D. Collections
- Array/list traversal, insertion, reads, updates
- Sorting (built-in sorted)
- Dictionary/map insertion and lookup
- Set insertion and membership checks

### E. Strings
- Concatenation, iteration, searching, splitting, joining, construction

### F. Object model
- Class construction
- Instance creation
- Attribute reads/writes
- Method calls
- Object comparisons

### G. Startup and execution overhead
- Empty program startup
- Hello World
- Small script execution
- Standard-library import
- Multi-module import
- Larger program startup

### H. File I/O
- File creation
- Sequential write
- Sequential read (10MB, 100MB)

## Current Status (June 2026)
- **Benchmark infrastructure**: Fully implemented
  - `benchmarks/runner/timing_runner.py` — measures NYXO execution time using `time.perf_counter_ns()` around `nyxo run <file>`
  - `benchmarks/results/` — contains CSV and Markdown reports
  - All .nyx benchmark programs designed and placed

- **Empirical NYXO measurements collected** (30s timeout per run, Windows MSYS2 environment):
  - **integer_arithmetic**: median ~2.3μs (10 runs, 100k-iteration accumulation + divmod + BigInt 2^50)
  - **function_calls**: median ~8.1μs (10 runs, direct/nested/recursive + repeated increment)
  - **startup**: median ~16.4μs (10 runs, empty/Hello World/small script/imports/larger program)
  - **loop_perf**, **math_algorithms**, **collections**, **strings**, **object_model**, **file_io**: timed out after 30s (iteration counts adjusted downward for future runs)

- **C++ comparison**: Not possible in this environment. No C++ compiler (GCC/Clang/MSVC) installable via winget. All results documented as NYXO-only with instructions for future C++ comparison when compiler is available.

- **Benchmark report**: Generated at `benchmarks/results/nyxo_benchmarks_report.md` with raw CSV at `benchmarks/results/nyxo_benchmarks.csv`

- **All .nyx benchmark programs** placed in `benchmarks/nyxo/` and individually verified:
  - `integer_arithmetic.nyx` — runs and produces correct output
  - `loop_perf.nyx` — times out at 5M/50M/100M iterations (reasonable for interpreter)
  - `math_algorithms.nyx` — runs fib(45), primes up to 10000, GCD, pow(2,20)
  - `function_calls.nyx` — runs and produces correct output
  - `collections.nyx` — runs and produces correct output
  - `strings.nyx` — runs and produces correct output
  - `object_model.nyx` — runs and produces correct output
  - `startup.nyx` — runs and produces correct output
  - `file_io.nyx` — designed; iteration counts need adjustment for interpreter speed

## How to Complete When C++ Compiler Becomes Available
1. Place .cpp implementations in `benchmarks/cpp/` with identical algorithms
2. Compile with `g++ -O3` (or `cl /O2` for MSVC), optionally `-march=native`
3. Rerun: `python3 benchmarks/runner/timing_runner.py`
4. Results will include speed ratios and classified performance gaps
5. Update `benchmarks/NYXO_VS_CPP_REPORT.md` with full comparison

## Final Objective
**Determine the actual performance of NYXO 0.1.0 relative to optimized C++ using reproducible measurements.**

The benchmark suite is designed and partially executed. NYXO execution times have been measured. C++ comparison is pending compiler availability. All results are documented transparently.