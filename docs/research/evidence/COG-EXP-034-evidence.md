# Evidence for the 30B placement pilot

Owner: [COG-EXP-034](../record/COG-EXP-034.md) · [Protocol](../../experiments/COG-EXP-034-protocol.md) · [Report](../../../reports/cognition/COG-EXP-034-report.md)

## Attempt 1 — stopped before model setup

26 December 2026, 01:58:48–01:59:00 UTC. Source `5818385a0c452b367997fe38d865240fb4c697d0`. One Tesla T4. Seed 42 planned, no sampling reached. The launcher’s name and memory query returned `Tesla T4, 15360 MiB`. The unprivileged Python 3.13 process then failed in `main()` at line 768, `device = gpu()`, before creating the output directory. At line 210 the following command failed under `PATH=/usr/bin:/bin` and `LC_ALL=C` with no other environment entries:

```text
/usr/bin/nvidia-smi --query-gpu=index,uuid,name,compute_cap,driver_version,memory.total,memory.free --format=csv,noheader,nounits
```

`subprocess.CalledProcessError` reported exit 12. The failed query’s stdout was captured by `check_output` but not included in the traceback. Private stderr SHA-256 `cdb50cff4d45d6248efb0b0088b361037a07ce8f5df9bee81fa15e0a8bde5846`. Verified empty return archive, controller exit 1, session termination, zero active assignments and no remaining sessions. No retry. The original one-hour allowance was not reset.
