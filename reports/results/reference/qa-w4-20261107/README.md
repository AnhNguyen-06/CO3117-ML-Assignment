# Historical E2/E8, executed locally on 07/11/2026

These files are byte-for-byte copies from the preserved W4 worktree. Do not
rewrite their configuration hashes, git revision, warnings or measured times.
They used the earlier v0 configuration including `feature_selection: null`;
E2 additionally explored one-hot frequencies 5/10/50 and RF. The RF results are
**reference-only**, not required reduced-grid runs and not heldout test scores.

Required current E2 LR and E8 LR/RF runs are in `reports/results/E2.csv` and
`E8.csv`, with diagnostics computed using the current pipeline. No E9, k-NN or
NB tuning is added to the reduced scope.

Original source/output hashes, environment and validation records are retained
in `reports/evidence/qa-reduced/legacy/`. The original source revision was
`dbdb3b8+dirty`; a later local-only preservation commit is `3ab4bb4`. Do not treat
that later archive commit as the revision which originally produced the scores.
The current script provides a rerunnable implementation for the required scope;
the old RF reference is not claimed certified on current main or fresh Colab.
