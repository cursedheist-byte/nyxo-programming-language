# release/ artifacts

This directory holds the NYXO 0.1.0 release artifacts.

| File | Status |
|---|---|
| `nyxo.exe` | **Updated tiered build** (interpreter, bytecode VM, specialization, native JIT; SHA-256 `89bdc3cc887bf948937cbca4e16472501684699dc61a3adf81c50296573d9d41`). This is the same binary used for `benchmarks/results/raw/optimized-0.1.0/`. |
| `checksums.txt` | SHA-256 for `nyxo.exe` updated to the tiered build; hashes for the three legacy artifacts below are unchanged. |
| `nyxo-setup-0.1.0.exe` | Original 0.1.0 bootstrap installer (embeds the original Tier 0 `nyxo.exe`, SHA-256 `d7e98ac5…`). Inno Setup is not available on the performance-development host, so it was not rebuilt. |
| `nyxo-source-0.1.0.zip` | Original 0.1.0 bootstrap source archive, kept for provenance; it predates the performance work. The current source is the `main` branch of the repository. |
| `nyxo-language-support-0.1.0.vsix` | VS Code language extension (independent of the runtime binary). |

The original Tier 0 executable is preserved as
`benchmarks/baselines/nyxo-0.1.0-original.exe` and is the `nyxo-base`
comparator in the final benchmark set. See `RELEASE_NOTES.md`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md` and
`docs/adr/0009-tiered-execution-implementation.md` for details.
