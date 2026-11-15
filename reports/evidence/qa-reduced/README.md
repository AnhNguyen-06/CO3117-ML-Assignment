# AN1.3 / AN1.4 / AN2.1 evidence

- Timestamped JSON at this directory's root: explicit current E0/E2/E8 CPU runs,
  environment/configuration, train-position hash and source-file hashes. Native
  libraries are limited to one thread, joblib to four workers for the recorded run.
- `notebook-dev-local.json`: execution in a new local Jupyter kernel with
  `FULL_RUN=False`; missing team inputs are explicitly listed. Notebook outputs
  remain in ignored local `data/`, not in the submitted PR notebook.
- `validation.json`: targeted tests and static checks for this handoff.
- `legacy/`: original evidence from 07/11 W4, carried as historical reference.
  Its 45-grid scope and older test counts do **not** describe the new reduced run.

These records are not fresh Colab certification, a peer approval, a defaults
freeze, or evidence that E6 has been run. Historical and current CSV records keep
their actual hashes/dates; reference rows are not relabeled as new runs.
Source and original output hashes describe bytes at execution/preservation time;
Git's LF/CRLF checkout conversion can change raw text hashes on another platform.
