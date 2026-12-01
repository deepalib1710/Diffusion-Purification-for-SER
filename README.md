# Does Diffusion Purification protect Speech Emotion Recognition (SER)? - An adaptive-attack evaluation

Evaluation of a speech emotion recognition (SER) classifier on IEMOCAP, defended with a prosody-conditioned
diffusion purifier. This is an evaluation study with results reported as they came out.

## What this repo contains
- `notebooks/01_report_pipeline.ipynb`: the original pipeline: base classifier, DiffWave purifier, joint fine-tuning, first evaluation.
- `notebooks/02_paper_experiments.ipynb`: the later experiments: fair noise-only baseline, adaptive attacks, epsilon sweep,
  adversarial-training baseline, replication on a second held-out session. Every training or evaluation cell saves progress and resumes after a Colab reset.
- `results/figures/`: epsilon-sweep plots.
- No data and no model weights are included (see "Data licence").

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

### Which runs the table shows
- **Session 1, original run.** The first experiments, held-out Session 1. The base classifier was the training epoch that scored best on the test clips. This is test-set selection, which makes the numbers a little too good.
- **Session 1, retrained.** The same Session 1 test clips, with the base classifier retrained from scratch and the final epoch kept, without looking at the test clips. We did this to check how much the original selection mattered.
- **Session 2.** A different pair of speakers held out, trained the same way as the Session 1 rerun (final epoch, no test-set selection).

The Session 1 rerun and Session 2 are the fair comparison. The original Session 1 run is kept for reference and for the experiments (epsilon sweep, purifier comparison, adversarial training) that were only done on it.

| Finding | Evidence |
|---|---|
| Non-adaptive accuracy under attack is inflated | Noise-only defence, non-adaptive PGD-10 vs adaptive EoT-PGD (K = 10, 30 steps, ε = 0.008), final-epoch base classifier. Session 1 (retrained): 45.8% to 16.7% [14.6, 19.0], difference -29.1 points, CI [-34.0, -24.7]. Session 2: 43.3% to 8.0% [6.5, 9.8], difference -35.3 points, CI [-41.0, -29.3]. The original Session 1 run (base classifier picked on the test clips) gave 46.6% to 26.3% [23.7, 29.0]. |
| Under adaptive attack the noise-only defence is below chance | Session 1 (retrained) 16.7%, Session 2 8.0%. Chance is 25%, majority-class rate 35.4%. The original Session 1 run gave 26.3%, so the exact size depends on how the base classifier was trained. |
| The attack behaves sensibly | Original Session 1 run: noise-only accuracy under EoT falls steadily with epsilon: 47.0 / 45.2 / 39.8 at ε = 0.001 / 0.002 / 0.004, then 26.3% at 0.008. |
| The purifier is not better than noise | Original Session 1 run, non-adaptive PGD-10, full set: purifier + joint classifier 33.1% (clean 33.4%) vs noise-adapted noise-only 46.6% (clean 49.3%). Noise-only is higher by 13.5 points, CI [+5.0, +21.7]. Under adaptive EoT-PGD (100 clips only, K = 5, 20 steps): purifier 36.0% [27.3, 45.8] vs noise-only 31.0%, difference -5.0 points, CI [-18.0, +7.6], so not separable at this sample size. The purifier's predictions concentrate on one class (70 of 100 are "sad"), and its clean accuracy (33.4%) is below the majority-class rate (35.4%). |
| Improving the purifier did not work | Fine-tuning it with an emotion-consistency loss (two variants, success criterion fixed in advance) did not beat the noise-only control. All variants are reported in the notebook. |
| Adversarial training did not work either | Session 1 only, original run. Recipe 1 collapsed: worst case over all attacks 5.0% [3.8, 6.4] at ε = 0.008. Recipe 2 (batch-norm frozen): clean 51.1%, worst case 0.6% [0.3, 1.3]. A single attack at ε = 0.008 gave 26.5% and 21.0% respectively, but accuracy rose with epsilon, so those were weak attacks. Both are failed baselines. |
| Non-adaptive details on the final-epoch runs | Clean / clean with noise / attack on the classifier alone / attack with noise. Session 1 (retrained): 56.4% / 48.7% / 0.1% / 45.8%. Session 2: 54.7% / 48.0% / 0.0% / 43.3%. |
| Coverage | The noise-only defence was tested on Sessions 1 and 2 of the five IEMOCAP sessions. The purifier and adversarial training were tested on Session 1 only. Sessions 3 to 5 were not tested. |

Intervals: brackets next to a single accuracy are Wilson 95% intervals. Brackets next to a difference (labelled CI) are dialog-bootstrap 95% intervals.

### Summary
The purifier's apparent robustness under the standard (non-adaptive) attack disappears once the attacker knows about the defence, and no defence we tested gives meaningful worst-case accuracy at epsilon = 0.008. In the non-adaptive test, a noise-only control scored higher than the purifier (Session 1: 46.6% vs 33.1%). Under adaptive attack, on a 100-clip sample, the two could not be separated. Noise-only falls to or below chance under adaptive attack on both sessions tested, and neither adversarial-training recipe produced a defence.

### Things the reader should know
- **One attack number can mislead.** At one point a single attack gave 26.5% for a model that scored only 8 to 11% under weaker attacks. A bigger attack budget can never help the model, so that attack had simply missed its weak spots. We now check for this, and for each clip we report the worst result over several attacks. (This worst-case method only works for models with no randomness.)
- **A model can score well under attack by ignoring the audio.** A model that always answers "neutral" gets 35.4%. Read every accuracy next to clean accuracy, chance (25%) and that 35.4% figure.
- **The original Session 1 model was picked using the test clips.** It was the training epoch that scored best on them, which makes its numbers a little too good. The Session 2 replication uses the last epoch instead, so it does not have this problem.
- **The purifier was tested on one session only.** We did not train a second purifier for another session.
- **Our attacks may not be the strongest possible.** If a stronger attack exists, the true accuracies would be lower than the ones we report, not higher.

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
