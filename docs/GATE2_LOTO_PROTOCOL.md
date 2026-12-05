# Gate 2 Protocol A: Conformer LOTO (Leave-One-Trial-Out)

- **Scope:** `18` subjects × `60` competing-talker trials = **`1,080` outer folds** (`build_loto_fold_splits`).
- **Outer Test Fold:** `1` held-out trial (`trial_index`), completely excluded from training, inner validation, and normalization.
- **Inner Validation Split:** `59` remaining trials of the same subject -> deterministic `10%` (`~6` trials via `i % 10 == 0`) reserved for early stopping (`patience=5`), remaining `~53` trials (`~1,272` windows at `2.0s` hop) for from-scratch training.
- **Initialization:** Fresh `CausalSixChannelNeuroConformer` (`340,092` params) per fold (`seed=44` in primary, plus multi-seed check in Stage B pilot).
- **Controls:** `zero_eeg`, `shuffled_eeg_time`, `swap_ab` (verified against `acc_5s_nonoverlap`), `mismatched_trial` (deranged within subject's trial pool), `time_shift_10s`.
- **Overfitting Monitoring:** Logs `train_acc_at_best`, `best_val_acc`, `best_epoch`, and full epoch-by-epoch `history` on every fold.
