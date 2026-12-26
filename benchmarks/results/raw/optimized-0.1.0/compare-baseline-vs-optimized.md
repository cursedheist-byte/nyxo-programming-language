### Regression comparison: `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\optimized-0.1.0` vs `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\baseline-0.1.0`

Threshold: 5.0% | geomean speedup (base/new): **10.438x** | regressions: 0 | checksum mismatches: 0

| Suite | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| bigint_arithmetic | nyxo | 122.587 | 71.396 | 1.717x | -41.8% | faster |
| branch_heavy | nyxo | 249.907 | 58.886 | 4.244x | -76.4% | faster |
| builtin_bulk | nyxo | 350.590 | 2.004 | 174.974x | -99.4% | faster |
| dict_ops | nyxo | 250.967 | 6.701 | 37.454x | -97.3% | faster |
| fibonacci_recursive | nyxo | 426.656 | 0.989 | 431.211x | -99.8% | faster |
| file_io | nyxo | 10.685 | 9.121 | 1.171x | -14.6% | faster |
| float_ops | nyxo | 363.207 | 110.527 | 3.286x | -69.6% | faster |
| function_calls | nyxo | 511.269 | 63.527 | 8.048x | -87.6% | faster |
| integer_arithmetic | nyxo | 323.945 | 76.410 | 4.240x | -76.4% | faster |
| list_ops | nyxo | 197.565 | 85.971 | 2.298x | -56.5% | faster |
| loops_nested | nyxo | 269.478 | 56.449 | 4.774x | -79.1% | faster |
| matrix_multiply | nyxo | 16.779 | 8.673 | 1.935x | -48.3% | faster |
| method_calls | nyxo | 748.069 | 39.807 | 18.792x | -94.7% | faster |
| object_alloc | nyxo | 559.399 | 41.042 | 13.630x | -92.7% | faster |
| primes_sieve | nyxo | 55.162 | 25.939 | 2.127x | -53.0% | faster |
| set_ops | nyxo | 261.424 | 0.884 | 295.790x | -99.7% | faster |
| sorting | nyxo | 370.293 | 3.462 | 106.957x | -99.1% | faster |
| string_ops | nyxo | 72.073 | 32.951 | 2.187x | -54.3% | faster |

| Startup | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| empty | nyxo | 6.488 | 6.663 | 0.974x | +2.7% | same |
| imports | nyxo | 7.572 | 7.809 | 0.970x | +3.1% | same |
