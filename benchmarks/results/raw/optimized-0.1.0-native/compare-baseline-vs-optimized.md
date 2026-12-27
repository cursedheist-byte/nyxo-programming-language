### Regression comparison: `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\optimized-0.1.0-native` vs `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\baseline-0.1.0`

Threshold: 5.0% | geomean speedup (base/new): **10.009x** | regressions: 1 | checksum mismatches: 0

| Suite | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| bigint_arithmetic | nyxo | 122.587 | 99.527 | 1.232x | -18.8% | faster |
| branch_heavy | nyxo | 249.907 | 58.903 | 4.243x | -76.4% | faster |
| builtin_bulk | nyxo | 350.590 | 2.137 | 164.043x | -99.4% | faster |
| dict_ops | nyxo | 250.967 | 6.662 | 37.673x | -97.3% | faster |
| fibonacci_recursive | nyxo | 426.656 | 1.012 | 421.561x | -99.8% | faster |
| file_io | nyxo | 10.685 | 12.017 | 0.889x | +12.5% | REGRESSION |
| float_ops | nyxo | 363.207 | 132.437 | 2.742x | -63.5% | faster |
| function_calls | nyxo | 511.269 | 69.812 | 7.324x | -86.3% | faster |
| integer_arithmetic | nyxo | 323.945 | 71.458 | 4.533x | -77.9% | faster |
| list_ops | nyxo | 197.565 | 87.126 | 2.268x | -55.9% | faster |
| loops_nested | nyxo | 269.478 | 53.439 | 5.043x | -80.2% | faster |
| matrix_multiply | nyxo | 16.779 | 8.547 | 1.963x | -49.1% | faster |
| method_calls | nyxo | 748.069 | 40.171 | 18.622x | -94.6% | faster |
| object_alloc | nyxo | 559.399 | 44.317 | 12.623x | -92.1% | faster |
| primes_sieve | nyxo | 55.162 | 25.280 | 2.182x | -54.2% | faster |
| set_ops | nyxo | 261.424 | 0.663 | 394.138x | -99.7% | faster |
| sorting | nyxo | 370.293 | 3.664 | 101.075x | -99.0% | faster |
| string_ops | nyxo | 72.073 | 35.841 | 2.011x | -50.3% | faster |

| Startup | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| empty | nyxo | 6.488 | 6.127 | 1.059x | -5.6% | faster |
| imports | nyxo | 7.572 | 7.245 | 1.045x | -4.3% | same |
