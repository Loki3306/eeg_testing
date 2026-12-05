# Gate 1 DTU Data Split & Contiguous Story-Block Validation

**Source Verified:** `data/audio_mapping.json` via `identify_and_validate_story_blocks()` (`src/evaluation/causal_ridge_diagnostic.py`) and `tests/test_gate1_adversarial_diagnostic.py`.

---

## 1. Global Dataset Invariants Verified Across All 18 Subjects

- **Subjects:** `18` (`S1` .. `S18`)
- **Competing-Talker Trials per Subject:** `60` (`1,080` total trials; BioSemi single-talker/baseline triggers `252` and `254` excluded in `dtu_raw_loader.py`)
- **Talker Inventory:** Strictly 2 talkers across the entire dataset (`aske` = male, `marianne` = female; `124` unique `.wav` files across `11` stories: `aske_story1..6`, `marianne_story1..5`)
- **Within-Subject Audio Disjointness:**
  - Duplicate `wavA` within subject: **`0 / 18` subjects**
  - Duplicate `wavB` within subject: **`0 / 18` subjects**
  - Overlap between `wavA` (attended) and `wavB` (unattended) within subject: **`0 / 18` subjects**
- **Contiguous Story-Block Invariant:**
  - In **18 / 18 subjects**, `n_contiguous_runs == n_unique_attended_stories`. Every attended story was presented as **one single unbroken sequence of consecutive trials**, never revisited later in the session.
  - **Total Contiguous Story Blocks Across Cohort:** **`98` blocks** (`min = 4`, `median = 5.5`, `max = 7`).

---

## 2. Critical Finding for Conformer Within-Subject CV Design

> **Why Naive 6-Fold Story-Block `GroupKFold` Is Invalid on Half the Cohort:**  
> Only **8 of 18** subjects have 6 story blocks (`S1, S4, S10, S11, S12, S15, S16, S17`), **1** subject has 7 blocks (`S7`), **7** subjects have **5 blocks** (`S2, S3, S5, S6, S9, S13, S14`), and **2** subjects (`S8, S18`) have **only 4 blocks**!  
> Calling `GroupKFold(n_splits=6)` grouped by `attended_story` fails mathematically on all 9 subjects with `< 6` blocks.  
> Therefore:
> 1. **Gate 1 LOBO** uses exact **Leave-One-Story-Block-Out (`n_splits = B_s in {4,5,6,7}`, `98` total folds across the 18 subjects)**.
> 2. If we proceed to Conformer within-subject evaluation in Gate 2, we must either use **exact `B_s`-fold LOBO (`98` folds — actually 10 folds *fewer* than `18 × 6 = 108`!)** or split blocks `> 12` trials into two sub-blocks separated by a `1-trial (50s)` buffer gap so every subject has `>= 6` buffered sub-blocks while preserving both male-attended and female-attended blocks in training.

---

## 3. Verified Per-Subject Trial & Contiguous Story-Block Table

| Subject | Trials | Male Att | Female Att | Story Blocks (`B_s`) | Block Trial Counts (`trial_0 .. trial_59` order) | Ordered `(attended_story, n_trials)` |
|---|---:|---:|---:|---:|---|---|
| **S1** | 60 | 34 | 26 | **6** | `[17, 12, 11, 3, 6, 11]` | `(marianne_story3,17), (aske_story1,12), (aske_story2,11), (marianne_story1,3), (marianne_story2,6), (aske_story3,11)` |
| **S2** | 60 | 30 | 30 | **5** | `[13, 17, 9, 12, 9]` | `(marianne_story5,13), (marianne_story3,17), (aske_story5,9), (aske_story1,12), (aske_story2,9)` |
| **S3** | 60 | 32 | 28 | **5** | `[9, 17, 12, 11, 11]` | `(aske_story5,9), (marianne_story3,17), (aske_story1,12), (aske_story2,11), (marianne_story5,11)` |
| **S4** | 60 | 36 | 24 | **6** | `[3, 6, 13, 12, 11, 15]` | `(marianne_story1,3), (marianne_story2,6), (aske_story3,13), (aske_story1,12), (aske_story2,11), (marianne_story3,15)` |
| **S5** | 60 | 26 | 34 | **5** | `[10, 7, 23, 9, 11]` | `(aske_story4,10), (aske_story6,7), (marianne_story4,23), (aske_story5,9), (marianne_story5,11)` |
| **S6** | 60 | 32 | 28 | **5** | `[12, 11, 17, 9, 11]` | `(aske_story1,12), (aske_story2,11), (marianne_story3,17), (aske_story5,9), (marianne_story5,11)` |
| **S7** | 60 | 38 | 22 | **7** | `[3, 6, 13, 10, 7, 12, 9]` | `(marianne_story1,3), (marianne_story2,6), (marianne_story5,13), (aske_story4,10), (aske_story6,7), (aske_story1,12), (aske_story2,9)` |
| **S8** | 60 | 20 | 40 | **4** | `[9, 17, 23, 11]` | `(aske_story5,9), (marianne_story3,17), (marianne_story4,23), (aske_story3,11)` |
| **S9** | 60 | 24 | 36 | **5** | `[13, 10, 7, 23, 7]` | `(marianne_story5,13), (aske_story4,10), (aske_story6,7), (marianne_story4,23), (aske_story5,7)` |
| **S10** | 60 | 28 | 32 | **6** | `[23, 10, 7, 3, 6, 11]` | `(marianne_story4,23), (aske_story4,10), (aske_story6,7), (marianne_story1,3), (marianne_story2,6), (aske_story3,11)` |
| **S11** | 60 | 28 | 32 | **6** | `[23, 13, 3, 6, 10, 5]` | `(marianne_story4,23), (aske_story3,13), (marianne_story1,3), (marianne_story2,6), (aske_story4,10), (aske_story6,5)` |
| **S12** | 60 | 30 | 30 | **6** | `[3, 6, 10, 7, 13, 21]` | `(marianne_story1,3), (marianne_story2,6), (aske_story4,10), (aske_story6,7), (aske_story3,13), (marianne_story4,21)` |
| **S13** | 60 | 24 | 36 | **5** | `[10, 7, 13, 23, 7]` | `(aske_story4,10), (aske_story6,7), (marianne_story5,13), (marianne_story4,23), (aske_story5,7)` |
| **S14** | 60 | 30 | 30 | **5** | `[17, 12, 11, 13, 7]` | `(marianne_story3,17), (aske_story1,12), (aske_story2,11), (marianne_story5,13), (aske_story5,7)` |
| **S15** | 60 | 34 | 26 | **6** | `[17, 3, 6, 12, 11, 11]` | `(marianne_story3,17), (marianne_story1,3), (marianne_story2,6), (aske_story1,12), (aske_story2,11), (aske_story3,11)` |
| **S16** | 60 | 30 | 30 | **6** | `[23, 10, 7, 13, 3, 4]` | `(marianne_story4,23), (aske_story4,10), (aske_story6,7), (aske_story3,13), (marianne_story1,3), (marianne_story2,4)` |
| **S17** | 60 | 36 | 24 | **6** | `[12, 11, 3, 6, 13, 15]` | `(aske_story1,12), (aske_story2,11), (marianne_story1,3), (marianne_story2,6), (aske_story3,13), (marianne_story3,15)` |
| **S18** | 60 | 22 | 38 | **4** | `[23, 9, 13, 15]` | `(marianne_story4,23), (aske_story5,9), (aske_story3,13), (marianne_story3,15)` |
