### Regression comparison: `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\wip-promote` vs `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077\benchmarks\results\raw\optimized-0.1.0-pre-promotion`

Threshold: 5.0% | geomean speedup (base/new): **1.597x** | regressions: 0 | checksum mismatches: 0

| Suite | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |
|---|---|---:|---:|---:|---:|---|
| bigint_arithmetic | nyxo | 102.661371 | None | - | - | only-base |
| bigint_arithmetic | nyxo-base | 134.689331 | None | - | - | only-base |
| bigint_arithmetic | python | 27.4665 | None | - | - | only-base |
| branch_heavy | nyxo | 107.620 | 60.941 | 1.766x | -43.4% | faster |
| branch_heavy | nyxo-base | 310.152 | 230.254 | 1.347x | -25.8% | faster |
| branch_heavy | python | 87.614 | 68.117 | 1.286x | -22.3% | faster |
| builtin_bulk | nyxo | 2.117156 | None | - | - | only-base |
| builtin_bulk | nyxo-base | 422.861099 | None | - | - | only-base |
| builtin_bulk | python | 0.4892 | None | - | - | only-base |
| dict_ops | nyxo | 7.026433 | None | - | - | only-base |
| dict_ops | nyxo-base | 268.641948 | None | - | - | only-base |
| dict_ops | python | 1.1251 | None | - | - | only-base |
| fibonacci_recursive | nyxo | 1.04022 | None | - | - | only-base |
| fibonacci_recursive | nyxo-base | 476.265668 | None | - | - | only-base |
| fibonacci_recursive | python | 19.1507 | None | - | - | only-base |
| file_io | nyxo | 13.418436 | None | - | - | only-base |
| file_io | nyxo-base | 12.979984 | None | - | - | only-base |
| file_io | python | 7.6952 | None | - | - | only-base |
| float_ops | nyxo | 217.290 | 110.627 | 1.964x | -49.1% | faster |
| float_ops | nyxo-base | 405.044 | 281.205 | 1.440x | -30.6% | faster |
| float_ops | python | 126.216 | 101.638 | 1.242x | -19.5% | faster |
| function_calls | nyxo | 112.198591 | None | - | - | only-base |
| function_calls | nyxo-base | 839.827775 | None | - | - | only-base |
| function_calls | python | 95.6955 | None | - | - | only-base |
| integer_arithmetic | nyxo | 187.591 | 74.200 | 2.528x | -60.4% | faster |
| integer_arithmetic | nyxo-base | 508.770 | 282.495 | 1.801x | -44.5% | faster |
| integer_arithmetic | python | 179.689 | 95.666 | 1.878x | -46.8% | faster |
| list_ops | nyxo | 138.608694 | None | - | - | only-base |
| list_ops | nyxo-base | 265.466213 | None | - | - | only-base |
| list_ops | python | 98.5544 | None | - | - | only-base |
| loops_nested | nyxo | 122.931 | 58.907 | 2.087x | -52.1% | faster |
| loops_nested | nyxo-base | 299.991 | 220.832 | 1.358x | -26.4% | faster |
| loops_nested | python | 93.653 | 88.657 | 1.056x | -5.3% | faster |
| matrix_multiply | nyxo | 9.936809 | None | - | - | only-base |
| matrix_multiply | nyxo-base | 20.820617 | None | - | - | only-base |
| matrix_multiply | python | 6.0431 | None | - | - | only-base |
| method_calls | nyxo | 65.464973 | None | - | - | only-base |
| method_calls | nyxo-base | 993.713378 | None | - | - | only-base |
| method_calls | python | 13.7644 | None | - | - | only-base |
| object_alloc | nyxo | 57.21879 | None | - | - | only-base |
| object_alloc | nyxo-base | 645.726442 | None | - | - | only-base |
| object_alloc | python | 13.5152 | None | - | - | only-base |
| primes_sieve | nyxo | 30.475854 | None | - | - | only-base |
| primes_sieve | nyxo-base | 58.254003 | None | - | - | only-base |
| primes_sieve | python | 20.9947 | None | - | - | only-base |
| set_ops | nyxo | 0.713109 | None | - | - | only-base |
| set_ops | nyxo-base | 266.908407 | None | - | - | only-base |
| set_ops | python | 0.6737 | None | - | - | only-base |
| sorting | nyxo | 3.947257 | None | - | - | only-base |
| sorting | nyxo-base | 463.196277 | None | - | - | only-base |
| sorting | python | 3.8062 | None | - | - | only-base |
| string_ops | nyxo | 47.383785 | None | - | - | only-base |
| string_ops | nyxo-base | 95.495939 | None | - | - | only-base |
| string_ops | python | 14.823 | None | - | - | only-base |
