# AN1.5 — preprocessing decision worksheet (not a freeze)

Status on 13/11/2026: **not frozen**. Do not start E5 using this worksheet as approval.
The M1a target of 12/11 and merge target of 13/11 10:00 require progress confirmation;
remaining work must be coordinated within the group's 17/11 deadline.

| Source | Evidence | Proposal / decision still needed |
|---|---|---|
| E1a — Thành | PR #20: mean 0.65506; median 0.65497; iterative 0.65519 F1-macro | Thành proposes median; wait for Bảo review/merge and Colab evidence |
| E2 — Quang Anh | Current 3 LR configs + historical RF reference; AN1.3 handoff | Review actual scores, dimensions and convergence warning; no automatic decision from reference RF |
| E3 — Bảo | No E3.csv fetched on 13/11 | Need scaler comparison on LR/SVM |
| E4 — Bảo | No E4.csv fetched on 13/11 | Compare F1, dimensions and time; explain simpler choice when scores are close |
| E8 — Quang Anh | Current 4 groups × LR/RF; AN1.3 handoff | Evaluate both models' tradeoffs; do not add usage |

Before freezing: input CSVs/hashes and provenance reviewed/merged; record why each
key is retained/changed; Thành reviews Quang Anh's defaults PR. E5 (Thành) then uses
that merged configuration. Changing preprocessing afterwards requires repeating E5.
No changes to `defaults` have been made as part of this preparation.

Possible rule inputs: retain median if supported by reviewed E1a; inspect one-hot
versus other encoders without treating ordinal warnings as a converged optimum;
do not enable PCA solely because a score loss is under one fold std; keep feature
engineering off if its small LR benefit is outweighed by simplicity or RF loss.
These are discussion points, not final choices on behalf of the group.
