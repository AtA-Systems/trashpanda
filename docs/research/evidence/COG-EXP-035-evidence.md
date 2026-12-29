# Driver and transfer evidence

Owner: [COG-EXP-035](../record/COG-EXP-035.md) · [Protocol](../../experiments/COG-EXP-035-protocol.md) · [Report](../../../reports/cognition/COG-EXP-035-report.md)

26 December 2026, 02:09:01–02:09:32 UTC, source `20e4cc14543b16c3896ef90d901bfa29c8244657`. First recovery attempt, one Tesla T4, driver 580.82.07, 14,913 MiB initially free. The unprivileged query exited 12, then passed with `/usr/lib64-nvidia`. Pinned runtime archive verification, dependency checks, version and device inspection passed. Build 13712, commit prefix `0376b39f9`, CUDA0 Tesla T4 (14,912 MiB, 14,807 MiB free per runtime).

`prepare()` line 342 called `download(MODEL, root)` and failed at the redirect check with `ValueError: unexpected asset redirect`. No model or server was started, no seed-42 request sent. The failed report contains neither server arguments nor a response. Verified its pinned asset metadata, runtime identity, device listing and failure against stderr. Private report SHA-256 `8737757174836d9c9ba99e65e18de569f88993573b1e76858e676c1dd9e48dfe`; stderr `bf603a23d7d109725764ce565eb3c4c8aa5b1009d5d69f6179a756e64e5ab274`. Controller exit 1, release confirmed, no sessions or active assignments. Original end 02:58:48 UTC retained.
