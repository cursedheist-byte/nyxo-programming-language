# release/ artifacts

This directory holds the NYXO 0.1.0 release artifacts.

| File | Status |
|---|---|
| `nyxo.exe` | **Updated tiered build with native AOT compiler** (interpreter, bytecode VM, specialization, native JIT; SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`, 14,569,919 bytes). This is the same binary measured in `benchmarks/results/raw/optimized-0.1.0-native/`, `confirm-0.1.0-native/` and `tier{0,1,2,3}-native-0.1.0/`, and used to build the 18 AOT binaries. |
| `checksums.txt` | SHA-256 for `nyxo.exe` updated to the tiered build; hashes for the three legacy artifacts below are unchanged. |
| `nyxo-setup-0.1.0.exe` | Original 0.1.0 bootstrap installer (embeds the original Tier 0 `nyxo.exe`, SHA-256 `d7e98ac5…`). Inno Setup is not available on the performance-development host, so it was not rebuilt. |
| `nyxo-source-0.1.0.zip` | Original 0.1.0 bootstrap source archive, kept for provenance; it predates the performance work. The current source is the `main` branch of the repository. |
| `nyxo-language-support-0.1.0.vsix` | VS Code language extension (independent of the runtime binary). |

The original Tier 0 executable is preserved as
`benchmarks/baselines/nyxo-0.1.0-original.exe` and is the `nyxo-base`
comparator in the final benchmark set. See `RELEASE_NOTES.md`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md`,
`docs/adr/0009-tiered-execution-implementation.md` and
`docs/adr/0010-native-compiler-backend.md` for details.
