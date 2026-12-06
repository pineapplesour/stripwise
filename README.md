# Stripwise

**Read the rhythm strip first. Then see where the AI looked.**

Stripwise is a practice tool for students learning to read single-lead ECG rhythm strips. You get a real 30-second recording, commit to an answer (normal, atrial fibrillation, another rhythm, or too noisy to read), and only then see the expert label, the model's answer, and *where in the strip* the model found its evidence, beat by beat. A second screen runs the same model on your own ECG file (for example an Apple Watch export) without uploading it anywhere.

- Live app: https://stripwise.pages.dev
- Demo video: https://youtu.be/7aDMy6XO62c
- Code: https://github.com/pineapplesour/stripwise

> For learning only. Stripwise is not a medical device, has not been clinically validated, and must not be used to make decisions about anyone's health.

## Who it is for and why

I am a second-year biomedical engineering student. Rhythm strips are taught with a handful of textbook examples, and the feedback loop is slow: you read a strip, someone tells you the answer, and you rarely learn *which part of the strip* should have told you. Meanwhile millions of people now record single-lead ECGs on watches and phones, and those strips look nothing like textbook figures: they are noisy, short, sometimes upside down.

Stripwise turns a public dataset of 8,528 real single-lead recordings into a practice pool (255 held-out 30 s strips: 80 normal, 70 AF, 90 other, 15 noisy, never used in training) and pairs each strip with a small model whose explanation is part of its computation, not a decoration:

1. **Commit first.** You answer before you see anything. Optionally tap the strip where you see the sign.
2. **Compare three readings.** Your answer, the dataset's expert label, and the model's probabilities.
3. **See the evidence on the strip.** A blue band marks the stretches that pushed the model to its answer. For "other rhythm" (early beats, pauses: local events) a triangle marks its single strongest moment and your tap is scored against it ("near the AI's strongest step", within 1 s; since the spot is right only about 6 times in 10, the app calls it a hint, not an answer key). Evidence strength is shown twice: a light tint behind the trace and a solid bar along the bottom edge whose height grows with strength, so it does not rely on colour shade alone. For AF, normal and noise the app says the evidence is spread across the strip. An overview of the whole 30 s sits above the paper; tap or drag it to jump, which matters on a phone where only a few seconds fit on screen.
4. **Check it by eye.** Under the trace, the time between beats (RR interval) is plotted as dots aligned with each beat, with the heart rate and a beat-to-beat irregularity number compared with typical normal, AF and other strips from the training set. The beat detector also lists the early beats it finds (an RR interval under 75% of the usual one, ignoring the first and last interval, which the recording edge can cut), independently of the AI, and your tap is scored against those too (within 0.5 s), so a tap can be checked against something other than the model.
5. **Session summary.** Your score and the model's score on the same 20 strips, per rhythm. Strips you have not seen come first next time. A teacher can share a fixed set as a link: `https://stripwise.pages.dev/?strips=A00253,A08332,A00252`.
6. **Accessibility:** see below (automated checks; no testing with disabled users yet).

## Accessibility

- Keyboard only: keys 1-4 pick a rhythm, Enter checks, focus then moves to "Next strip" so Enter continues; every control is a native button.
- Screen readers: the strip canvas has a text summary (duration, beats, rate, beat-to-beat change, and after checking the model's answer and evidence).
- Right and wrong are said in words ("Correct." / "Not quite.", "the model got this one wrong"), not by colour alone.
- Text contrast: all text colours meet WCAG AA 4.5:1 on their backgrounds (e.g. secondary grey #5d6673 on #f2f4f6 is 5.3:1, accent text #1b64da on white 5.4:1); the white-on-blue main button uses 19 px bold (large text, 3.7:1 against a 3:1 requirement).
- Mobile: tested at 390 px; the overview map replaces horizontal hunting.
- Probabilities are never shown as a certain 100%: above 99.5% the app shows ">99%".
- When the model reads a strip as noise, the detector's heart rate and beat-to-beat numbers are greyed out and marked unreliable.
- Canvas drawings: evidence strength is coded by bar height, not only by colour shade, and every colour the canvas uses for information meets WCAG 1.4.11 non-text contrast 3:1 (lowest: evidence bar on ECG paper 4.4:1, overview window frame 3.7:1); the canvas second labels meet 4.5:1. Checked by `e2e/contrast.py` alongside the DOM text.
- Not done: testing with screen-reader users or with people with low vision; the checks above are automated.

## How the AI works

```
ECG (any rate) -> resample to 300 Hz -> high-pass + robust scaling
  -> 1D residual CNN (stem + 7 residual blocks, 410k parameters, total stride 128)
  -> per-step class evidence: 4 classes x one value every 0.43 s      <- drawn as the blue band
  -> mean over time -> temperature-scaled softmax -> probabilities     <- the answer
```

- **Evidence from the computation itself.** The network is fully convolutional and ends in a 1x1 convolution, so it produces class evidence for every 0.43 s step and the final answer is the average of those steps (the class activation mapping idea, built into the network rather than computed afterwards by a separate saliency method). The answer averages the per-step logits, while the band shows each step's own softmax probability for the chosen class: a direct view of the per-step evidence, not an additive breakdown of the decision. Each step has a receptive field of about 10 s, so it sees several beats, which is what rhythm needs.
- **Runs in the browser, no ML runtime.** BatchNorm is folded into the convolutions at export (`ml/export.py`) and a 56-line pure-JavaScript forward pass (`site/js/model.js`) runs the network. A 30 s strip takes about 0.2 s in Chromium on a laptop and about 0.9 s with the CPU throttled 4x to approximate a mid-range phone (measured by `e2e/smoke.py`); not yet measured on real phones. Nothing is sent to a server, so a user's own ECG file never leaves the tab.
- **Same numbers in Python and in the browser.** `test/parity.test.mjs` runs the browser model on 60 reference practice strips (all four classes) and compares it with PyTorch: the largest probability difference is 4e-7, and the top class is identical on all 60.
- **Classical signal processing alongside.** The RR dots, heart rate and irregularity come from a Pan-Tompkins-style beat detector (`site/js/signal.js`), not from the network, so the student has an independent, checkable view of the rhythm.
- **Calibrated, and allowed to be unsure.** A temperature (0.7) fitted on the validation split makes the probabilities honest (expected calibration error 0.024 on the test split). Below 60% the app says the model is unsure.
- **How the band is drawn.** For each 0.43 s step the app takes the softmax over the four classes of that step's evidence and shades the step by the probability of the class the model chose (nothing below 25%). Each step sees about 10 s of signal, so the band points to a *region*, not a single beat (see "Does the evidence point at the right place?" below).

### Training

- Data: PhysioNet/Computing in Cardiology Challenge 2017, 8,528 single-lead AliveCor recordings (9-61 s, 300 Hz) with the revised expert labels `REFERENCE-v3.csv`: 5,076 normal, 758 AF, 2,415 other rhythm, 279 noisy.
- Split by a hash of the record name: 70% train (5,979), 15% validation (1,272), 15% test (1,277). The epoch, the temperature and every threshold were chosen on validation. One caveat: the round 1 stress tests ran on the test split, and the round 2 fix (higher high-pass cutoff, wander augmentation) was a response to the failure they found, so the test split did influence that one design change and the shipped robustness numbers are not fully independent of it.
- 60 epochs on CPU (about 20 s each), random 18 s crops, amplitude scaling, noise, occasional sign flips and (since round 2) synthetic baseline wander on half the crops; class-weighted cross-entropy. `ml/train.py`.
- Pre-processing: one-pole high-pass at about 0.5 Hz (the usual ECG monitor setting; round 1 used 0.24 Hz, see the failure below), then median/MAD scaling.

## Results (held-out test split, 1,277 recordings)

The challenge metric is the mean F1 of normal, AF and other rhythm. Our split is a hash split of the public training set, not the challenge's hidden test set, so the numbers are not comparable with the official leaderboard.

| | F1 normal | F1 AF | F1 other | F1 noisy | Challenge score | Accuracy |
|---|---|---|---|---|---|---|
| Stripwise CNN | 0.90 | 0.77 | 0.75 | 0.61 | **0.81** | 83.6% |
| Classical rule (AF if beat-to-beat change > 11.5%, threshold chosen on train) | - | 0.55 | - | - | - | - |
| 95% bootstrap interval (2,000 resamples, `ml/bootstrap_ci.py`, `eval/test_ci.json`) | 0.89-0.92 | 0.71-0.83 | 0.71-0.79 | 0.50-0.71 | 0.78-0.84 | 81.5-85.7% |

One trained model (one seed). With intervals this wide, differences of about 0.02 or less between conditions in the stress tests below are within noise.

Confusion on the test split (rows = expert label, columns = model):

| | Normal | AF | Other | Noisy |
|---|---|---|---|---|
| Normal (758) | 681 | 10 | 49 | 18 |
| AF (111) | 0 | 95 | 14 | 2 |
| Other (358) | 63 | 27 | 256 | 12 |
| Noisy (50) | 7 | 3 | 4 | 36 |

When the model is at least 60% sure (91% of strips) it is right 88% of the time; on the 9% it flags as unsure it is right only 45% of the time, so the "unsure" message carries information.

### Does the evidence point at the right place?

Test strips labelled "other rhythm" that contain isolated early beats (found by the classical detector, not the model: an RR interval under 75% of the median). For each, the strongest-evidence step is the step where the "other" evidence most exceeds the other classes. Two groups: all 228 such strips whatever the model answered, and the 160 the model calls "other" (the only case where the app shows the marker). Chance is a uniformly random time, computed exactly.

| Within | All labelled other (228) | Model says other (160) | Random time |
|---|---|---|---|
| 0.5 s of an early beat | 45% | 49% | 12% |
| 1 s | **57%** | **61%** | 21-22% |
| 2 s | 62% | 64% | 36% |

Median distance to the nearest early beat: 0.58 s (all) and 0.53 s (model says other). So the marker usually points at the event that makes the strip abnormal, well above chance, but not always and not to the exact beat; widening the tolerance to 2 s adds little, because the misses are mostly elsewhere in the strip. `eval/localisation.mjs`.

For AF, normal rhythm and noise the evidence is spread over most of the strip (the pattern *is* the whole strip), so the app only shows a single "strongest evidence" spot, and only scores the student's tap against it, when the model reads the strip as "other rhythm". For the other classes it says "spread across the strip".

### Beat detector

Checked against cardiologist beat annotations in the MIT-BIH Arrhythmia Database (45 records with lead MLII, 99,404 beats, cut into the same 30 s windows the app sees): **sensitivity 98.3%, positive predictivity 99.5%**. Worst records: 228 and 208 (sensitivity 87%, many ventricular beats of changing shape) and 207 (PPV 86%, long runs of flutter and bundle branch block). `eval/beats_mitdb.mjs`.

## Stress tests and failure cases

Run on the test split after each model was frozen (`ml/robustness.py`). Round 1 model (`eval/robustness_v1.json`) and the shipped round 2 model (`eval/robustness.json`):

| Condition | Round 1: score / AF recall | Shipped: score / AF recall |
|---|---|---|
| As recorded | 0.811 / 81% | 0.809 / 86% |
| Lead reversed (signal inverted) | 0.825 / 85% | 0.818 / 88% |
| Resampling round trip 300 -> 512 -> 300 Hz (the Apple Watch rate; not real watch data) | 0.811 / 81% | 0.809 / 86% |
| Mains hum, 0.1 mV at 60 Hz | 0.816 / 78% | 0.826 / 86% |
| White noise, SNR 20 dB | 0.817 / 82% | 0.810 / 85% |
| White noise, SNR 10 dB | 0.800 / 80% | 0.812 / 86% |
| First 15 s only | 0.781 / 77% | 0.775 / 78% |
| First 10 s only | 0.748 / 71% | 0.764 / 78% |
| **Baseline wander, 0.5 mV at 0.3 Hz** | **0.683 / 44%** | **0.825 / 84%** |

Real recorded noise from the MIT-BIH Noise Stress Test Database (electrode motion `em`, muscle artefact `ma`, baseline wander `bw`; a random segment added to each test record at the given signal-to-noise power ratio; shipped model, `eval/robustness_nstdb.json`):

| Real noise | SNR 12 dB: score / AF recall | 6 dB | 0 dB |
|---|---|---|---|
| Electrode motion | 0.80 / 86% | 0.78 / 85% | 0.75 / 79% |
| Muscle artefact | 0.81 / 84% | 0.81 / 84% | 0.75 / 71% |
| Recorded baseline wander | 0.81 / 85% | 0.81 / 86% | 0.81 / 85% |

What these show:

- **Baseline wander was the clear failure, and we fixed it.** In round 1, slow wander like breathing or arm movement (0.3 Hz) got through the 0.24 Hz high-pass filter and AF recall fell from 81% to 44%. Round 2 raised the high-pass to about 0.5 Hz and added synthetic wander to half the training crops; under the same test AF recall is 84% and the clean-signal score is unchanged (0.811 vs 0.809). Caveat: the wander test is now similar to the training augmentation, so it is a weaker test than it was in round 1. Real recorded noise is in the second table: recorded wander leaves the score unchanged even at 0 dB, while electrode motion and muscle noise at 0 dB (noise as strong as the ECG) lower the score to 0.75.
- **Lead reversal costs a little.** The shipped model scores 0.818 on inverted leads (round 1: 0.825), slightly below its clean score; the wander fix did not come for free everywhere.
- **Shorter recordings cost accuracy.** With 10 s instead of 30 s, the score drops from 0.81 to 0.76. The app refuses files under 9 s.
- **"Other rhythm" is hard and mixed.** 63 of 358 "other" strips are called normal and 27 are called AF; the class mixes ectopic beats, blocks, tachycardia and more, and a single lead often cannot separate them. Frequent early beats in particular can look irregular enough to be called AF (A00252 below).
- **Noisy strips are the weakest class (F1 0.61)**, partly because there are only 279 of them.
- **Labels are not ground truth.** The dataset's labels were revised after the challenge (we use version 3, `REFERENCE-v3.csv`), so some may still be wrong. When the model confidently disagrees, the app asks the student to look again rather than trusting either side. We did not re-review labels ourselves.
- **Not validated on Apple Watch recordings.** The rate round trip is harmless, but we have no labelled watch data, so the "own file" screen is explicitly a demonstration.
- **No user study yet.** Whether seeing the evidence band makes students better at reading new strips is the main open question; we have not tested it with people.

### How it was tested

- `npm test` (Node 20+; it runs `node --test test/*.test.mjs`, and also runs in GitHub Actions on every push): parity of the browser model with PyTorch on 60 reference practice strips (all four classes); beat detector and irregularity on synthetic regular, irregular and inverted rhythms; Apple Health CSV, plain CSV and unit detection; rejection of non-ECG files.
- `e2e/smoke.py`: Playwright drives the deployed site on desktop (1440 px) and mobile (390 px) through a full 20-strip session, the overview map and the own-file screen, failing on any console error. The screenshots come from this script.
- `e2e/contrast.py`: measures the WCAG contrast of every visible text element on every screen (109 elements, AA) and of the 11 colours the canvas uses for information (non-text 3:1, canvas text 4.5:1); fails under threshold; all pass.

## Representative inputs and outputs

Real outputs of the shipped model on practice strips (record names from the dataset):

| Input | Expert label | Model output | What the student sees |
|---|---|---|---|
| A00253: 30 s, rate 92/min, RR dots scattered | AF | AF >99% | Band along most of the strip; beat-to-beat change 25% (typical normal strip 2%, typical AF 18%) |
| A08332: regular rhythm, a pair of early beats at 8.9 and 9.2 s followed by a long pause | Other | Other 98% | Strongest evidence at 9.6 s, on the early pair; the RR dots dip twice and then jump up |
| A00252: regular rhythm with early beats at 3.8, 8.9, 13.4 and 17.8 s | Other | AF 74% | "The model got this one wrong": repeated early beats make the rhythm look irregular. Beat-to-beat change is only 5%, close to a normal strip: a useful hint, though not a rule (that number alone reaches only AF F1 0.55) |
| A01892: fast (138/min), almost regular, labelled AF | AF | AF 70% | Correct but less sure; beat-to-beat change 12%, between typical normal and AF |
| A07109: labelled too noisy | Noisy | Noisy 77% | Correct (the round 1 model said Normal 38%, unsure) |
| `sample-applewatch-format.csv` (record A03792, AF, rewritten as a 512 Hz Apple Health export) | AF | AF 99.8% (shown as ">99%") | Resampled to 300 Hz; rate 57/min, beat-to-beat change 26% |

## Run it yourself

```
python3 -m http.server 8000 -d site     # open http://localhost:8000
npm test                                 # Node 20+; node --test test/*.test.mjs, or node --test test/ (via test/index.js)
```

Rebuild the model and the deck (CPU only, about 25 minutes):

```
# data: https://physionet.org/content/challenge-2017/1.0.0/ (training2017.zip + REFERENCE-v3.csv) into DATA/
python ml/prep.py DATA && python ml/dump_for_node.py DATA
python ml/train.py DATA runs/s1 60 0 && python ml/export.py runs/s1 site
node eval/stats.mjs DATA > site/data/stats.json && node eval/make_deck.mjs DATA site
python ml/parity_dump.py runs/s1 site test/fixtures/parity.json && npm test
python ml/robustness.py DATA runs/s1 eval/robustness.json; node eval/baseline.mjs DATA > eval/baseline.json
node eval/localisation.mjs DATA > eval/localisation.json
python ml/robustness.py DATA runs/s1 eval/robustness_nstdb.json NSTDB   # NSTDB = em/ma/bw from physionet.org/content/nstdb
# beat detector: MIT-BIH Arrhythmia Database into MITDB/, then
python ml/mitdb.py MITDB && node eval/beats_mitdb.mjs MITDB > eval/beats_mitdb.json
```

Python: torch (CPU), numpy, scipy. Browser: no dependencies, no build step.

## What was built during the event, and what was not

Built during AI OpenBuild (6-7 December 2026, before the 10 December deadline): the whole app, the training pipeline and model, the pure-JS inference, the beat detector, the practice deck, all tests and evaluations in this repository.

Pre-existing and used as is: the PhysioNet 2017 and MIT-BIH datasets, PyTorch, NumPy, SciPy, Playwright (tests only). The CNN design follows the common residual 1D-CNN pattern used for ECG; the beat detector follows the Pan-Tompkins idea (band-pass, derivative, squaring, moving integration, threshold).

**AI assistance:** most of the code, the training and evaluation scripts and this write-up were written with Claude Code (Anthropic's AI coding agent). The demo video narration is synthesised speech (Microsoft Edge TTS). No AI model was used to generate data or labels.

## Credits and licenses

- Recordings and labels: Clifford GD, Liu C, Moody B, Lehman LH, Silva I, Li Q, Johnson AE, Mark RG. *AF Classification from a Short Single Lead ECG Recording: the PhysioNet/Computing in Cardiology Challenge 2017.* Computing in Cardiology 2017. Data from PhysioNet (Goldberger et al., Circulation 2000), Open Data Commons Attribution License v1.0. The 255 practice strips in `site/data/deck.bin` (index `deck.json`) and the sample file are taken from this dataset (test split).
- Real noise for stress tests: Moody GB, Muldrow WE, Mark RG. *A noise stress test for arrhythmia detectors.* Computers in Cardiology 1984. MIT-BIH Noise Stress Test Database, PhysioNet, ODC-By 1.0. Not redistributed here.
- Beat annotations for testing: Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE EMB Magazine 2001. PhysioNet, ODC-By 1.0. Not redistributed here.
- Code: MIT license.

Made by Hyeongbin Park (solo: idea, data, model, app, testing), Yonsei University, Biomedical Engineering.
