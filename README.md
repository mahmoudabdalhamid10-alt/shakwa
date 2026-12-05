# شكوى · Shakwa

**From symptoms to a ranked list of likely conditions.** A small, honest machine-learning
project on open medical data: a clean dataset, a model, and a demo you can open in a browser.

Built on **DDXPlus** (49 conditions, 223 clinical findings, 1.29M synthetic patients),
released under CC-BY 4.0.

```
pip install -r requirements.txt
python scripts/run_all.py          # downloads, builds, trains, evaluates, rebuilds the demo
open demo/index.html               # or double-click it - the model runs in the browser
```

---

## What it does

You enter a patient's age, sex and the findings they report. The model returns the 49
conditions ranked by probability. It works with one finding or with forty: the same model
is trained to cope with partial information, so the ranking sharpens as you add findings
instead of falling apart.

The demo is a single HTML file with the model weights inlined. No server, no API key, no
network call. It runs offline and the patient data never leaves the page.

## Results (held-out test split, 134,529 cases never seen in training)

| findings known | top-1 correct | top-3 correct |
|---|---|---|
| 1 | 28.3% | 47.1% |
| 2 | 58.8% | 81.5% |
| 3 | 77.5% | 94.1% |
| 5 | 92.5% | 99.5% |
| 8 | 97.1% | 100% |
| all reported findings | **99.71%** | 100% |

Macro-F1 0.9966, log-loss 0.0081, expected calibration error 0.0006 after temperature
scaling. Majority-class baseline: 1.5%.

### Read those numbers carefully

The 99.7% headline is real, and it is **inflated by how this dataset is built**. DDXPlus
generates a patient by starting from a condition and running it through a rule-based
diagnosis engine, so the full evidence list nearly identifies the disease by construction.
A model that reads a complete list is mostly recovering the generator's rules, not
reasoning like a clinician.

The number that means something is the curve: **28% top-1 from a single presenting
complaint, 92% from five findings.** Even that is optimistic for real patients, because
these are synthetic cases with no noise, no comorbidity, no half-remembered symptoms, and
only 49 possible conditions instead of thousands. On real patients expect materially worse.
Do not quote 99.7% as a clinical accuracy.

Weakest classes are the clinically confusable ones, which is the right failure mode:

| condition | F1 | most confused with |
|---|---|---|
| Acute rhinosinusitis | 0.91 | Chronic rhinosinusitis (295 cases) |
| Chronic rhinosinusitis | 0.95 | Acute rhinosinusitis |
| Acute laryngitis | 0.99 | Viral pharyngitis (44 cases) |
| Unstable angina | 0.99 | Stable angina (43 cases) |

Full tables: [`reports/metrics.json`](reports/metrics.json),
[`reports/per_class.csv`](reports/per_class.csv).

## How it works

1. **Features.** One column per evidence-value pair: 514 findings, plus age and sex.
   Binary symptoms are one column each; categorical and multi-choice findings get one
   column per value, so a patient can carry several pain locations at once.
2. **Model.** Multinomial logistic regression over the multi-hot matrix. Chosen on purpose:
   it trains in 94 seconds on one CPU, its probabilities are meaningful, and it exports to
   a few hundred kilobytes of JSON that plain JavaScript can run. A gradient-boosted model
   would score higher on the synthetic split and would not fit in a browser tab.
3. **Training with missing findings.** Each training case is seen three times, with 30%,
   60% and 100% of its findings kept. That is what makes the model usable at 2 findings
   instead of only at 20.
4. **Calibration.** A single temperature, fitted on the validation split, is applied before
   the softmax. It cuts the calibration error to near zero without touching the ranking.
5. **Evaluation.** Only the test split is reported. Accuracy is broken down by how many
   findings were available, per class, and by confusion pairs.

## Repository layout

```
scripts/download_data.py     fetch DDXPlus from figshare (no account needed)
scripts/build_dataset.py     raw files -> cases.csv.gz, features.npz, data dictionary
scripts/train.py             fit + calibrate (--stage fit), evaluate (--stage eval)
scripts/export_model.py      model -> demo/model.json (weights, labels, priors)
scripts/build_demo.py        model.json -> demo/index.html (self-contained)
scripts/run_all.py           all of the above, in order
src/shakwa/                  small importable helpers (encode, predict)
data/sample_cases.csv        5,000 cases to browse
docs/DATA_DICTIONARY.md      every column and all 516 features, explained
demo/index.html              the interface (works offline)
reports/                     metrics, per-class table, confusion matrix
```

## The data

[DDXPlus](https://mila-iqia.github.io/ddxplus/), English variant, DOI
[10.6084/m9.figshare.22687585](https://doi.org/10.6084/m9.figshare.22687585),
**CC-BY 4.0**. Created by Tchango, Valders, Kengne, Goulet, Bottemanne, Toussaint,
Dallaire, Babin, Bacon, Nadeau, Bouthillier and Vincent (NeurIPS 2022 Datasets and
Benchmarks track). Attribution text is in [`NOTICE`](NOTICE); the licence is in
[`LICENSE-DATA`](LICENSE-DATA).

The full built dataset (`data/cases.csv.gz`, 1.29M rows) is generated by the download and
build scripts and is not committed, because it is 223 MB. Everything needed to rebuild it
byte for byte is in this repo.

## Limitations

- **Synthetic patients.** No real clinical data. Every number here is an upper bound.
- **49 conditions, acute-care biased.** DDXPlus's own authors note it is weighted toward
  high-mortality conditions and a deliberately small differential.
- **Complete-evidence leak.** As above: a full finding list nearly identifies the label.
- **Not a medical device.** No regulatory clearance, no clinical validation, no triage use.
  It is a teaching and portfolio project.
- **Arabic labels are hand-written** for this project (`scripts/labels_ar.py`), not a
  certified medical translation. Worth a review before any real use.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Data: CC-BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
Model weights are a derived work of the data: CC-BY 4.0, attribution required.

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
