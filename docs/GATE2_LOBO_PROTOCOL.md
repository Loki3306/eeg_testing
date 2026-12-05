# Gate 2 Protocol B: Conformer LOBO (Leave-One-Story-Block-Out)

- **Scope:** `18` subjects × `B_s in {4, 5, 6, 7}` verified contiguous attended-story blocks = **`98` outer folds** (`build_lobo_fold_splits`).
- **Outer Test Fold:** `1` entire contiguous story block (`3..23` trials). Zero trials from the outer block enter training or validation.
- **Inner Validation Split (Story-Block-Disjoint):** `1` remaining story block selected deterministically (`rem_blocks[test_block_id % len(rem_blocks)]`) for early stopping; remaining `B_s - 2` blocks used for from-scratch training.
- **4-Block Subject Note (`S8`, `S18`):** Holding out 1 test block + 1 validation block leaves `2` training blocks (`24–38` trials). **Stage B Representative Pilot** explicitly benchmarks `S8`'s 4-block fold (`lobo_b0`) to verify convergence and generalization gap before launching all `98` folds.
- **Aggregation:** Block results are aggregated within each subject before computing `N=18` subject-level means, 95% bootstrap CIs, and paired comparisons against Gate 1 Ridge `LOBO` (`58.70%`).
