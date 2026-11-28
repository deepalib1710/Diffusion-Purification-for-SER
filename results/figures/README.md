Both plots show accuracy under attack against the perturbation bound epsilon (log scale, x-axis). The dotted grey line is chance (25%) and the dashed grey line is the majority-class rate (35.4%). All results are for held-out Session 1 (1,085 test clips).

## eps_sweep_full_K10_s30_0.001_0.002_0.004.png
Produced by notebook cell N8.
- **Adversarial training (recipe 1):** the first adversarial-training model, attacked with a single PGD-50 attack with 3 random restarts. This is **not** the worst case over attacks, so the curve overstates what the model can resist. The per-clip worst case for this model is at most 5.0% (see `results/outputs.md`, N9).
- **Noise-only:** the noise-adapted classifier with Gaussian noise added, attacked with the adaptive EoT-PGD attack (K = 10, 30 steps).
- Epsilon values: 0.001, 0.002, 0.004. The point at 0.008 is not on this figure.

## adv_trained_bnfrozen_seed0_eps_full.png
Produced by notebook cell N7c.
- **Adversarial training (recipe 2, batch-norm frozen):** two curves, a single PGD-50 attack with 3 restarts, and the worst case over all attacks with epsilon at or below the plotted value.
- The single-attack curve rises at epsilon 0.008. That rise is the sign of a weak attack, because a larger budget can never improve a model's true accuracy. The worst-case curve does not rise and is the number to trust.
- Epsilon values: 0.001, 0.002, 0.004, 0.008.

To regenerate: run SETUP, then N8 (or N6c followed by N7c). The notebook saves each figure to `paper_ckpt` on Google Drive.
