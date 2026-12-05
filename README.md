# شكوى · Shakwa

**From symptoms to a ranked list of likely conditions.** A small, honest machine-learning
project on open medical data: a clean dataset, a model, and a demo you can open in a browser
or on a phone.

Built on **DDXPlus** (49 conditions, 516 findings, 1.29M synthetic patients, CC-BY 4.0), with a
free-text layer trained and scored against two real-language symptom corpora.

```
pip install -r requirements.txt
python scripts/run_all.py          # download, build, train, evaluate, rebuild the demo
open demo/index.html               # or double-click it - the model runs in the browser
```

---

## What it does

You enter age, sex and the findings a patient reports, or you just type the complaint in
Arabic or English. The model returns the 49 conditions ranked by probability. It works with
one finding or with forty: the same model is trained to cope with partial information, so the
ranking sharpens as findings are added instead of falling apart.

The demo is a single HTML file with the model weights inlined. No server, no API key, no
network call. It runs offline, and nothing the patient types leaves the page.

## Results

Held-out test split, 134,529 cases never seen in training. Every model below was scored on
exactly the same cases and the same random subset of findings at each size.

| findings known | v1 top-1 | **v2 top-1** | v2 top-3 |
|---|---|---|---|
| 1 | 28.3% | **37.9%** | 64.0% |
| 2 | 58.8% | **67.7%** | 89.3% |
| 3 | 77.5% | **83.1%** | 97.1% |
| 5 | 92.5% | **94.0%** | 99.8% |
| 8 | 97.1% | **97.2%** | 100% |
| 12 | 98.5% | 98.5% | 100% |
| all reported findings | 99.71% | **99.71%** | 100% |

Macro-F1 0.9966, log-loss 0.0107, expected calibration error 0.0037 at full evidence.
Majority-class baseline: 6.5%.

![accuracy by number of findings](reports/accuracy_by_findings.png)

### Read those numbers carefully

The 99.7% headline is real, and it is **inflated by how this dataset is built**. DDXPlus
generates a patient by starting from a condition and running it through a rule-based diagnosis
engine, so a complete finding list nearly identifies the disease by construction. A model that
reads a complete list is mostly recovering the generator's rules, not reasoning like a clinician.

The number that means something is the left end of the curve: **37.9% top-1 from a single
presenting complaint, 94% from five findings.** That is where a person actually starts, and it
is where this version is genuinely better than the last one: +9.6 points at one finding, +8.9 at
two, +5.6 at three.

Even that is optimistic for real patients. These are synthetic cases with no noise, no
comorbidity, no half-remembered symptoms, and only 49 possible conditions instead of thousands.
Do not quote 99.7% as a clinical accuracy.

Weakest classes are the clinically confusable ones, which is the right failure mode:

| condition | F1 | most confused with |
|---|---|---|
| Acute rhinosinusitis | 0.91 | Chronic rhinosinusitis (295 cases) |
| Chronic rhinosinusitis | 0.95 | Acute rhinosinusitis |
| Acute laryngitis | 0.99 | Viral pharyngitis (54 cases) |
| Unstable angina | 0.99 | Stable angina (43 cases) |

Full tables: [`reports/metrics.json`](reports/metrics.json),
[`reports/per_class.csv`](reports/per_class.csv),
[`reports/confusion_matrix.png`](reports/confusion_matrix.png).

## What actually made it better

The old model was multinomial logistic regression. Three candidates were trained on the same
data and scored the same way:

| model | 1 finding | 2 | 3 | 5 | 8 | all |
|---|---|---|---|---|---|---|
| v1 multinomial logistic regression | 28.3% | 58.8% | 77.5% | 92.5% | 97.1% | 99.71% |
| gradient boosting (LightGBM) | 36.6% | 61.5% | 76.2% | — | — | 99.63% |
| per-evidence log-odds + learned weights | 37.2% | 67.8% | 83.2% | 93.9% | 97.2% | 99.69% |
| embedding MLP | 37.9% | 67.4% | 82.8% | 93.9% | 97.2% | 99.71% |
| **blend of the last two (shipped)** | **37.9%** | **67.7%** | **83.1%** | **94.0%** | **97.2%** | **99.71%** |

Two honest notes on that table:

- **Gradient boosting lost.** It was given 60 rounds on a 200k-row subsample with 15 leaves,
  which is what one CPU could do here, and it still trails both other families at every point
  except full evidence. The `—` cells were not measured: its prediction pass alone exceeded the
  time budget. It is not shipped.
- **The blend won on validation, not on test.** The shipped model was chosen by mean top-1 on
  the validation split across 1, 2, 3, 5 and 8 findings: 75.81% for the blend against 75.65%
  for the per-evidence model and 75.67% for the MLP. It was then confirmed once on the test
  split. The margin is small; the two families are close to tied, and the table above shows
  both rather than claiming a winner that the evidence does not support.

Most of the gain came from the training distribution, not from model capacity. v1 trained each
case three times at 30/60/100% of its findings, which on average still leaves several findings,
so a one-finding query was out of distribution. v2 draws a random number of findings per replica
uniformly between 1 and the case's full count, so the model is actually trained where it is used.

## Real-language data

Two corpora were added, and they are **reported separately and never merged into the headline
number**, because their label spaces are not DDXPlus's:

| source | rows | labels | licence | finds ≥1 usable finding |
|---|---|---|---|---|
| [Gretel symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) | 1,065 | 22 | Apache-2.0 | 94.3% |
| [Symptom2Disease](https://huggingface.co/datasets/NeuronZero/Symptom2Disease) | 1,200 | 24 | Apache-2.0 | 91.6% |

What they buy is a **free-text layer**: 100 symptom phrases in English and Egyptian Arabic that
turn a typed complaint into the structured findings the model understands. A person can write
"عندي سخونية وكحة من ٣ أيام وضيق نفس" and the page activates fever, cough and breathlessness.

End-to-end, on the rows whose label really exists in DDXPlus (so the two label spaces can be
compared at all):

| source | pneumonia top-1 | pneumonia top-3 | GERD top-1 | GERD top-3 |
|---|---|---|---|---|
| Gretel | 26% (n=47) | 89% | 33% (n=49) | 39% |
| Symptom2Disease | 36% (n=50) | 94% | 34% (n=50) | 36% |

GERD is weak and it is left in the table rather than dropped: "heartburn" alone does not
separate reflux from the other upper-abdominal conditions, and the free text rarely carries the
aggravating and relieving factors that would.

A classifier trained inside each source alone scores 94.2% (Gretel) and 97.2%
(Symptom2Disease) in 5-fold cross-validation. That is **not** comparable to the 99.7% above: it
is a 22- and a 24-class problem, on a corpus written in one style, evaluated on itself. It is a
reference point for how much signal a short complaint carries, nothing more.

**Where the data is still synthetic:** every case the 49-condition model learns from is
generated by DDXPlus. The real-language corpora are small (about 2,300 rows), they are
themselves partly LLM-rewritten, and they cover 24 conditions of which only two exist in
DDXPlus. They improve how a typed complaint is read. They do not make the accuracy estimate
real-world. Real clinical text, real comorbidity, real noise and thousands of conditions would
all push these numbers down.

## How it works

1. **Features.** One column per finding: 514 evidence-value pairs, plus age and sex. Binary
   symptoms are one column each; categorical and multi-choice findings get one column per value,
   so a patient can report several pain sites at once.
2. **Per-evidence model.** For every finding and condition, `log P(finding | condition) -
   log P(finding)` is estimated by counting on the full training split. Each finding then votes
   for every condition with that fixed profile, weighted by one learned scalar saying how far to
   trust it: `score_c = b_c + Σ w_i · L[i,c]`. Counting instead of fitting the direction makes it
   stable on rare findings, and the whole model is 516 × 49 numbers.
3. **Embedding MLP.** Each finding gets a 32-dimensional embedding, the active ones are pooled,
   and the pool goes through a 2-layer network. A linear skip from findings straight to
   conditions means the network contains the logistic baseline as a special case.
4. **Blend and calibration.** The two probability vectors are averaged 50/50 and a single
   temperature, fitted on the validation split, is applied before the softmax.
5. **Explanations.** For every condition, the page recomputes the score with each finding
   removed, one at a time. The difference is what that finding contributed, exactly, with no
   approximation.
6. **Evaluation.** Only the test split is reported, at each finding count, per class, and by
   confusion pair. Model selection uses the validation split.

## The interface

Arabic-first, right-to-left, with an English toggle. Every finding and condition is shown in
both languages, with Arabic labels written for this project (`scripts/labels_ar.py`) rather than
machine-translated. Age and sex are explicit inputs, probability bars are proportional and
labelled with the number, each condition can be expanded to show which findings lifted it, and
the layout is single-column below 860px so it works on a phone. Dark mode follows the system
setting.

## Repository layout

```
scripts/download_data.py     fetch DDXPlus from figshare (no account needed)
scripts/build_dataset.py     raw files -> cases.csv.gz, features.npz, data dictionary
scripts/bench_common.py      shared splits, exact-k finding subsets, metrics
scripts/bench_models.py      the four candidate models, each resumable
scripts/bench.py             train / predict / compare the candidates
scripts/finalize.py          pick the winner, export demo/model.json, write reports/
scripts/lexicon.py           the bilingual symptom phrase lexicon
scripts/text_layer.py        score the free-text layer on both real-language corpora
scripts/build_demo.py        model.json -> demo/index.html (self-contained)
scripts/make_reports.py      figures
scripts/run_all.py           all of the above, in order
src/shakwa/                  small importable helpers (encode, predict)
data/sample_cases.csv        5,000 cases to browse
docs/DATA_DICTIONARY.md      every column and all 516 findings, explained
demo/index.html              the interface (works offline)
reports/                     metrics, per-class table, confusion matrix, v1 snapshots
```

`reports/v1_*` keeps the previous version's numbers, figures and screenshots, so the
before/after in this README can be checked rather than taken on trust.

## Limitations

- **Synthetic patients.** No real clinical data in the 49-condition model. Every accuracy number
  here is an upper bound.
- **49 conditions, acute-care biased.** DDXPlus's own authors note it is weighted toward
  high-mortality conditions and a deliberately small differential.
- **Complete-evidence leak.** As above: a full finding list nearly identifies the label.
- **Free text is a lexicon, not a language model.** It matches phrases and handles negation. It
  does not parse tense, severity or anatomy it was not written for, and an unusual phrasing
  simply finds nothing.
- **Not a medical device.** No regulatory clearance, no clinical validation, no triage use. It is
  a teaching and portfolio project.
- **Arabic labels are hand-written** for this project, not a certified medical translation.
  Worth a review before any real use.

## What changed from v1

- The model is a blend of a per-evidence log-odds model and an embedding MLP, chosen on
  validation, instead of multinomial logistic regression. +9.6 points at one finding.
- Training now draws a random number of findings per replica, so the low-evidence range is
  in distribution.
- Real-language data and a bilingual free-text layer were added, with per-source metrics.
- The interface was rebuilt: bilingual, RTL, mobile, with explanations.
- Two bugs fixed: the v1 partial-evidence evaluation set every patient's age to 100 and dropped
  the sex feature for women, and the v1 downloader kept a truncated CSV if an extraction was
  interrupted, silently shrinking the test split.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). DDXPlus data: CC-BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
Model weights are a derived work of the data: CC-BY 4.0, attribution required. The two
real-language corpora are Apache-2.0; see [`NOTICE`](NOTICE).

## Citation

```bibtex
@inproceedings{tchango2022ddxplus,
  title     = {DDXPlus: A New Dataset For Automatic Medical Diagnosis},
  author    = {Tchango, Arsene Fansi and Valders, Remi and Kengne, William and
               Goulet, Jean-Philippe and Bottemanne, Luc and Toussaint, Pierre and
               Dallaire, Simon and Babin, Francois and Bacon, Pierre-Luc and
               Nadeau, Philippe and Bouthillier, Xavier and Vincent, Pascal},
  booktitle = {Thirty-sixth Conference on Neural Information Processing Systems
               Datasets and Benchmarks Track},
  year      = {2022}
}
```
