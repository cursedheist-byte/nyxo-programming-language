### Regression comparison: `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\optimized-0.1.0-native` vs `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\baseline-0.1.0`

Threshold: 5.0% | geomean speedup (base/new): **1.050x** | regressions: 3 | checksum mismatches: 0

| Suite | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| bigint_arithmetic | nyxo-aot | None | 0.2794 | - | - | only-new |
| bigint_arithmetic | cpp | 0.319 | 0.299 | 1.067x | -6.3% | faster |
| bigint_arithmetic | rust | 0.315 | 0.312 | 1.011x | -1.1% | same |
| bigint_arithmetic | python | 27.484 | 27.337 | 1.005x | -0.5% | same |
| branch_heavy | nyxo-aot | None | 0.313299 | - | - | only-new |
| branch_heavy | cpp | 0.320 | 0.322 | 0.993x | +0.7% | same |
| branch_heavy | rust | 0.288 | 0.296 | 0.971x | +3.0% | same |
| branch_heavy | python | 69.870 | 72.748 | 0.960x | +4.1% | same |
| builtin_bulk | nyxo-aot | None | 0.0915 | - | - | only-new |
| builtin_bulk | cpp | 0.238 | 0.235 | 1.011x | -1.1% | same |
| builtin_bulk | rust | 0.163 | 0.164 | 0.994x | +0.6% | same |
| builtin_bulk | python | 0.431 | 0.428 | 1.007x | -0.7% | same |
| dict_ops | nyxo-aot | None | 0.031799 | - | - | only-new |
| dict_ops | cpp | 0.073 | 0.066 | 1.103x | -9.3% | faster |
| dict_ops | rust | 0.075 | 0.075 | 0.995x | +0.5% | same |
| dict_ops | python | 1.118 | 1.077 | 1.038x | -3.6% | same |
| fibonacci_recursive | nyxo-aot | None | 0.002799 | - | - | only-new |
| fibonacci_recursive | cpp | 0.153 | 0.161 | 0.953x | +5.0% | same |
| fibonacci_recursive | rust | 0.172 | 0.175 | 0.984x | +1.6% | same |
| fibonacci_recursive | python | 25.191 | 19.370 | 1.300x | -23.1% | faster |
| file_io | nyxo-aot | None | 1.590099 | - | - | only-new |
| file_io | cpp | 2.038 | 1.792 | 1.137x | -12.0% | faster |
| file_io | rust | 2.219 | 1.772 | 1.252x | -20.1% | faster |
| file_io | python | 7.670 | 3.627 | 2.115x | -52.7% | faster |
| float_ops | nyxo-aot | None | 0.4417 | - | - | only-new |
| float_ops | cpp | 1.142 | 0.681 | 1.677x | -40.4% | faster |
| float_ops | rust | 1.183 | 1.386 | 0.854x | +17.2% | REGRESSION |
| float_ops | python | 99.615 | 120.867 | 0.824x | +21.3% | REGRESSION |
| function_calls | nyxo-aot | None | 0.347799 | - | - | only-new |
| function_calls | cpp | 0.611 | 0.584 | 1.046x | -4.4% | same |
| function_calls | rust | 0.826 | 0.799 | 1.034x | -3.3% | same |
| function_calls | python | 64.447 | 56.656 | 1.138x | -12.1% | faster |
| integer_arithmetic | nyxo-aot | None | 0.6132 | - | - | only-new |
| integer_arithmetic | cpp | 0.815 | 0.815 | 0.999x | +0.1% | same |
| integer_arithmetic | rust | 0.849 | 0.844 | 1.006x | -0.6% | same |
| integer_arithmetic | python | 100.547 | 100.423 | 1.001x | -0.1% | same |
| list_ops | nyxo-aot | None | 0.1009 | - | - | only-new |
| list_ops | cpp | 0.213 | 0.209 | 1.023x | -2.2% | same |
| list_ops | rust | 0.249 | 0.242 | 1.026x | -2.6% | same |
| list_ops | python | 64.532 | 64.754 | 0.997x | +0.3% | same |
| loops_nested | nyxo-aot | None | 0.201799 | - | - | only-new |
| loops_nested | cpp | 0.368 | 0.359 | 1.024x | -2.3% | same |
| loops_nested | rust | 0.400 | 0.397 | 1.006x | -0.6% | same |
| loops_nested | python | 84.549 | 81.590 | 1.036x | -3.5% | same |
| matrix_multiply | nyxo-aot | None | 0.006099 | - | - | only-new |
| matrix_multiply | cpp | 0.007 | 0.006 | 1.015x | -1.5% | same |
| matrix_multiply | rust | 0.049 | 0.049 | 1.012x | -1.2% | same |
| matrix_multiply | python | 4.809 | 4.366 | 1.101x | -9.2% | faster |
| method_calls | nyxo-aot | None | 0.0526 | - | - | only-new |
| method_calls | cpp | 0.081 | 0.079 | 1.028x | -2.7% | same |
| method_calls | rust | 0.123 | 0.123 | 0.996x | +0.4% | same |
| method_calls | python | 11.977 | 11.535 | 1.038x | -3.7% | same |
| object_alloc | nyxo-aot | None | 0.136399 | - | - | only-new |
| object_alloc | cpp | 0.939 | 0.910 | 1.031x | -3.0% | same |
| object_alloc | rust | 0.060 | 0.059 | 1.019x | -1.8% | same |
| object_alloc | python | 12.356 | 12.302 | 1.004x | -0.4% | same |
| primes_sieve | nyxo-aot | None | 0.037099 | - | - | only-new |
| primes_sieve | cpp | 0.070 | 0.070 | 1.004x | -0.4% | same |
| primes_sieve | rust | 0.102 | 0.101 | 1.009x | -0.9% | same |
| primes_sieve | python | 19.761 | 18.826 | 1.050x | -4.7% | same |
| set_ops | nyxo-aot | None | 0.0175 | - | - | only-new |
| set_ops | cpp | 0.028 | 0.027 | 1.033x | -3.2% | same |
| set_ops | rust | 0.064 | 0.062 | 1.029x | -2.8% | same |
| set_ops | python | 0.578 | 0.666 | 0.867x | +15.3% | REGRESSION |
| sorting | nyxo-aot | None | 0.111199 | - | - | only-new |
| sorting | cpp | 0.167 | 0.163 | 1.023x | -2.3% | same |
| sorting | rust | 0.199 | 0.194 | 1.023x | -2.2% | same |
| sorting | python | 3.849 | 3.403 | 1.131x | -11.6% | faster |
| string_ops | nyxo-aot | None | 0.309 | - | - | only-new |
| string_ops | cpp | 0.502 | 0.447 | 1.123x | -10.9% | faster |
| string_ops | rust | 0.298 | 0.261 | 1.144x | -12.6% | faster |
| string_ops | python | 11.214 | 10.624 | 1.056x | -5.3% | faster |

| Startup | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| empty | cpp | 6.270 | 6.086 | 1.030x | -2.9% | same |
| empty | rust | 5.631 | 5.272 | 1.068x | -6.4% | faster |
| empty | python | 33.056 | 31.346 | 1.055x | -5.2% | faster |
| imports | cpp | 7.296 | 6.132 | 1.190x | -15.9% | faster |
| imports | rust | 5.923 | 5.227 | 1.133x | -11.7% | faster |
| imports | python | 57.250 | 51.811 | 1.105x | -9.5% | faster |
