# Does Diffusion Purification Protect Speech Emotion Recognition? An Adaptive-Attack Evaluation

Evaluation of a speech emotion recognition (SER) classifier on IEMOCAP, defended with a prosody-conditioned
diffusion purifier. This is an evaluation study with results reported as they came out.

## What this repo contains
- `notebooks/01_report_pipeline.ipynb`: the original pipeline: base classifier, DiffWave purifier, joint fine-tuning, first evaluation.
- `notebooks/02_paper_experiments.ipynb`: the later experiments: fair noise-only baseline, adaptive attacks, epsilon sweep,
  adversarial-training baseline, replication on a second held-out session. Every training or evaluation cell saves progress and resumes after a Colab reset.
- `results/figures/`: epsilon-sweep plots.
- No data and no model weights are included (see "Data and licence").

## How it works (short)
1. **Classifier.** A CNN (BatchNorm) + BiLSTM + attention network on 4 s, 16 kHz audio, predicting neutral / happy (incl. excited) / sad / angry.
2. **Attack.** PGD, L-infinity bound ε = 0.008 on the raw waveform, 10 steps, aimed at the classifier alone (non-adaptive).
3. **Purifier.** Add Gaussian noise to the (possibly attacked) audio at diffusion step t* = 3 (noise std about 0.0806), then run 4 reverse steps of a
   DiffWave network (12 layers, 64 channels, T = 50) conditioned on HuBERT-Base features plus a pYIN F0 contour (769-D), taken from the input audio.
4. **Joint fine-tuning.** The classifier is fine-tuned on a 50/50 mix of clean and purified audio with the purifier frozen.
5. **Controls added later.** (a) a noise-only control: the same fine-tuning recipe with plain Gaussian noise in place of the purifier;
   (b) adaptive attacks (EoT-PGD) that differentiate through the noise or the noise plus the diffusion network;
   (c) an epsilon sweep; (d) an adversarial-training baseline.

## Setup
IEMOCAP, 4 classes. Train: Sessions 2 to 5 (4,446 utterances). Test: Session 1 (1,085 utterances, 28 dialogs).
Chance is 25%; always predicting neutral gives 35.4%. Confidence intervals: Wilson intervals, and a dialog-level bootstrap
(resampling whole dialogs 2,000 times), because clips inside one dialog are correlated.

## Results (Session 1, 1,085 test clips)

| Finding | Evidence |
|---|---|
| Non-adaptive accuracy under attack is inflated | Noise-only defence, non-adaptive PGD-10 vs adaptive EoT-PGD (K = 10, 30 steps, ε = 0.008). Session 1: 46.6% to 26.3% [23.7, 29.0], difference -20.4 points, dialog-bootstrap 95% CI [-23.2, -17.9]. Session 2: 43.3% to 8.0% [6.5, 9.8], difference -35.3 points, CI [-41.0, -29.3]. |
| Under adaptive attack the noise-only defence is at or below chance | Session 1: 26.3%. Session 2: 8.0%. Chance is 25%. Majority-class rate: 35.4% in Session 1 [check the Session 2 value in the R0 output]. The size of the drop differs between sessions. |
| Replication on a second session | Held-out Session 2 (1,023 clips, 30 dialogs), final-epoch base classifier (no test-set selection). Noise-adapted classifier: clean 54.7%, with noise 48.0%, and the attack aimed at the classifier alone takes it to 0.0% without noise and 43.3% with noise. Adaptive EoT-PGD takes the noise-only defence to 8.0%. Direction replicates; magnitude differs. |

### Summary
The purifier's apparent robustness under the standard (non-adaptive) attack disappears once the attacker knows about the defence, and no defence we tested gives meaningful worst-case accuracy at epsilon = 0.008. In the non-adaptive test, a noise-only control scored higher than the purifier (Session 1: 46.6% vs 33.1%). Under adaptive attack, on a 100-clip sample, the two could not be separated. Noise-only falls to or below chance under adaptive attack on both sessions tested, and neither adversarial-training recipe produced a defence.

### Things the reader should know
- A single strong attack is not enough evidence of robustness. A larger-ε attack that scores *higher* than a smaller-ε attack is a weak attack, and we caught one of our own numbers this way. The notebook includes this monotone check and a per-clip worst case over attacks (valid only for deterministic models).
- Accuracy under attack rewards a defence that ignores its input. Always read it next to clean accuracy, chance and the majority-class rate.
- In the original Session-1 run, the base classifier was the epoch with the best accuracy on the test session. That is test-set selection and makes clean numbers slightly optimistic. The Session-2 replication uses the final epoch instead.
- The purifier result comes from one session. Training a second purifier was not done.
- The adaptive attacks are strong but not proven optimal. Results show we could not break the noise-only defence below chance with this attack, not that no attack could.

## How to run (Google Colab, GPU)
1. Put IEMOCAP and the precomputed HuBERT/F0 features on your Drive and edit the paths at the top of the SETUP cell.
2. Run `SETUP` first after **every** runtime reset. It trains nothing.
3. Then run the cell you need. Long cells save progress to Drive and resume automatically. Do not change the settings of a half-finished run.
4. Order for the main experiments: SETUP, N0, N1, N2, N3, N4. Replication: SETUP, R0, R1, R2, R3, R4.

## Data licence
IEMOCAP is distributed by USC under its own licence and is not included here. Obtain it from the owners.
Model weights are not included because they were trained on it. 

## Contributors
Deepali Banka, Soumistha Bhuyan, Suvarna Bhatnagar

Paths in the notebook point to Google Drive and need editing for your setup.
