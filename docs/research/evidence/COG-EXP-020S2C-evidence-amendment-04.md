# S2C · Early stop and verification

Owner: [COG-EXP-020S2C](../record/COG-EXP-020S2C.md)

Amends: [Original evidence](COG-EXP-020S2C-evidence.md) · [Decision](../record/COG-J-085.md) · [Report](../../../reports/cognition/COG-EXP-020S2C-report.md#early-stop)

The [extension](../record/COG-J-081.md) resumed all twelve [verified starts](COG-EXP-020S2C-evidence-amendment-01.md) concurrently on one Tesla T4, Torch 2.14.1+cu130, CUDA 13.0, commit `88410a6efb1bee94a4c77676e22af593ff9a85aa`. The controller requested compute at 05:21:35 UTC on 24 December 2026. Manual session termination was confirmed at 11:07:27 UTC, about 20,752 seconds of 43,200 including staging and release. Zero assignments and zero usage rate were confirmed. The controller was stopped after release; there was no normal worker finish event. Count neither uncommitted updates nor unacknowledged validations as retained. At least 800 additional updates appeared in progress logs beyond the last saves, separate from earlier interruptions.

In `reports/cognition/COG-EXP-020S2C-stop.json` replay every losses prefix with `scripts.converge_ms6_s2.decision`, starting at 610 in increments of 125. Compare the previous prefix rate to the rate used, the decision to its saved policy, and the initial segment to the first-window receipt. There were 419 extension acknowledgements (52,375 additional retained updates). CPU restoration of both checkpoints per trajectory verified digests, config, cursor, scaler load, full histories, finite weights, optimizer steps and rates. Some best and latest files share bytes. The separate Drive mirror paused on a DriveError; none of the twelve final latest states has an extension Drive receipt. Verified storage is off-VM controller storage, not a verified cloud backup.
