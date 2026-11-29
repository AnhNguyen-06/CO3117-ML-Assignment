# Section 8 Draft: Teamwork, Task Allocation, and Collaboration Evidence

> **Author:** Cao Đức Thành (`TH4.1`)  
> **Target Section:** Section 8 (Teamwork and Contributions) of Course Report  
> **Context:** Class CC02, Group 09 (Machine Learning HK261, CO3117).  
> **Active Members:** Nguyễn Văn Quang Anh (2452073), Cao Đức Thành (2453164), Nguyễn Ngô Bảo (2452132).  
> **Former Member:** Phạm Tuấn Anh (withdrew on November 6, 2026).

---

## 8. Teamwork, Work Allocation, and Evidence of Collaboration

### 8.1. Team Evolution and Workload Redistribution
Our project team was initially formed with four members. On **November 6, 2026**, member **Phạm Tuấn Anh** officially withdrew from the course due to personal academic constraints.

Prior to his departure, Tuấn Anh contributed substantially to the foundational engineering of the project during Weeks 1–3, including:
- Designing the initial experiment runner framework (`modules/experiment_runner.py`, `grid_expansion.py`, `results_store.py`).
- Establishing the baseline pipeline configuration (`configs/kick.yaml`) and datasets manifest (`configs/datasets.yaml`).
- Executing the E0 dummy and baseline benchmarks (`reports/results/E0.csv`).
- Setting up the reproducible holdout split (`configs/split_kick.json`) and the primary development notebook skeleton (`notebooks/kick_pipeline.ipynb`).

Following Tuấn Anh's withdrawal, the remaining three members coordinated asynchronously through group messaging and shared written plans (`docs/QUY-UOC.md`, `docs/GIAO-VIEC.md`) to finalize a reduced-scope work plan on November 10 (Pull Requests #18–#19). The project workload was comprehensively restructured across three independent, self-contained functional domains so that no member's progress would be bottlenecked by another:

```
+-----------------------+---------------------------------------------------------------+---------------------+
| Member                | Primary Functional Responsibilities                           | Ownership Artifacts |
+-----------------------+---------------------------------------------------------------+---------------------+
| Nguyễn Văn Quang Anh  | - Repository administration and code review pipeline          | data_download.py    |
|                       | - Categorical encoding (E2) and feature engineering (E8)      | encoding.py, runner |
|                       | - Baseline E0, defaults freezing, final test evaluation (E6)  | plotting.py, eval   |
+-----------------------+---------------------------------------------------------------+---------------------+
| Cao Đức Thành         | - Missing data handling (E1a, E1b)                            | eda.py, cleaning.py |
|                       | - Traditional models (Logistic Regression, LinearSVC, RF)     | missing.py, trees   |
|                       | - Team coordination, LMS tracking, Teamwork doc & submission  | reports/evidence/   |
+-----------------------+---------------------------------------------------------------+---------------------+
| Nguyễn Ngô Bảo        | - Scaling (E3) and PCA dimensionality reduction (E4)          | scaling_reduction.py|
|                       | - TabNet deep learning pipeline (+5% bonus)                   | tabnet_pipeline.py  |
|                       | - Report compilation and final PDF typesetting                | reports/report.pdf  |
+-----------------------+---------------------------------------------------------------+---------------------+
```

### 8.2. Individual Contribution Breakdown
Throughout the assignment, each member operated with complete ownership over their designated modules while adhering to cross-functional code reviews. The overall project contribution is divided equally among the three active members (33.33% workload share each, corresponding to 100% individual credit):

```
+----------------------------+---------------+--------------------------------------+------------------+
| Full Name                  | Student ID    | Key Responsibilities & Deliverables   | Contribution (%) |
+----------------------------+---------------+--------------------------------------+------------------+
| Nguyễn Văn Quang Anh       | 2452073       | Infrastructure, E0/E2/E8, E6, Colab  | 33.33%           |
| Cao Đức Thành              | 2453164       | EDA, Imputation (E1a, E1b), LR/SVM/RF| 33.33%           |
| Nguyễn Ngô Bảo             | 2452132       | Scaling/PCA (E3, E4), TabNet (E7), PDF| 33.33%           |
+----------------------------+---------------+--------------------------------------+------------------+
| Total                      |               |                                      | 100.00%          |
+----------------------------+---------------+--------------------------------------+------------------+
```

### 8.3. Governance, Code Review, and Evidence Artifacts
Rather than holding formal synchronous meetings, Group 9 coordinated asynchronously through written task plans, online group messaging, and GitHub Pull Request reviews:
1. **Branching & Rotating Review Ring:**
   - Following initial repository setup, tasks were developed on separate feature branches and merged via Pull Requests.
   - For primary experiment and integration deliverables in the three-member phase (including PR #17 and PR #23–#28), code reviews followed a fixed cyclic ring: **Thành $\rightarrow$ Bảo $\rightarrow$ Quang Anh $\rightarrow$ Thành**, with documented `CHANGES_REQUESTED` $\rightarrow$ revision $\rightarrow$ `APPROVED` cycles on GitHub.
2. **Asynchronous Coordination & Written Task Tracking:**
   - Workload boundaries, experimental rules, and delivery handoffs were maintained in version-controlled planning documents (`docs/QUY-UOC.md`, `docs/GIAO-VIEC.md`, `docs/huong-dan/`), per-batch notes (`reports/notes/`), and online group chat discussions, summarized in `reports/evidence/collaboration.md`.
3. **Transparent Generative AI Logging:**
   - In accordance with course guidelines (§5.4) and verbal permission granted in lecture, all AI assistance for scaffolding, modular pipeline implementation support, unit testing, verification scripts, and formatting checks is transparently logged with timestamps, tools, and exact scopes in `reports/evidence/ai-usage-log.md`.
4. **Repository & Evidence Links:**
   - Source code, experiment logs, written task plans, and complete Pull Request / review history are publicly archived at `https://github.com/AnhNguyen-06/CO3117-ML-Assignment` (`reports/evidence/collaboration.md`, `reports/evidence/ai-usage-log.md`, and Pull Requests #1–#30).
