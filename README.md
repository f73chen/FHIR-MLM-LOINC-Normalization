# FHIR-MLM-LOINC-Normalization

[![tests](https://github.com/f73chen/FHIR-MLM-LOINC-Normalization/actions/workflows/tests.yml/badge.svg)](https://github.com/f73chen/FHIR-MLM-LOINC-Normalization/actions/workflows/tests.yml)

This is the code for the MASc thesis *Mapping Local Laboratory Codes to LOINC Using FHIR Patient Records* by
Fenglin (Grace) Chen (University of Waterloo, 2026). To run it, see [REPRODUCING.md](REPRODUCING.md).

![The task and the main results of the thesis on one page](docs/thesis_summary.png)

## The problem

Labs often record test results using local codes. For example, one lab labels serum sodium as "C1231" while another
lab calls it "SNA" ([McDonald et al., 2003](https://doi.org/10.1373/49.4.624)). The results can be exchanged between
hospitals, used to develop machine learning models, and pooled for research when coded using an interoperability
standard like LOINC®. Mapping local codes to LOINC is mostly slow and expensive manual work.

## The approach

The machine learning task is: given a patient's medical record, hide every lab test's local code, and predict the
hidden code as the best-fitting LOINC code.

I compared a FHIR-pretrained encoder (FHIR-MLM), BioClinical ModernBERT, Llama-3.1-8B, and a TF-IDF baseline on the
MIMIC-IV dataset, which contains de-identified patient admissions. The main contribution is measuring the effect of
using patient history for LOINC mapping.

One of the main challenges is test names, numbers, and units changing between sites. To simulate other sites, I
replaced test names with paraphrases, real institutional names, or nothing, and shifted numbers by published inter-lab
variations.

Although LLMs like ChatGPT are powerful, in [one study](https://doi.org/10.2196/92499) they only achieved up to 24%
accuracy when mapping MIMIC-IV test names with a few examples in the prompt. When given a curated list of candidate
target codes, LLM agents in that study scored 81–90%. But one of the best dropped to 39% when the candidate list
expanded to all LOINC codes.

## Results

![Bar chart of the four trained models. FHIR-MLM: accuracy per code 94.0% (95% confidence interval 91.0 to 96.5), 200M parameters, 1,895 lab results per second. TF-IDF: 89.2% (86.7 to 91.5), 12M, 23,667. Llama 3.1 8B: 88.6% (86.0 to 91.1), 8B, 27. BioClinical ModernBERT: 74.8% (71.0 to 78.5), 400M, 550.](docs/results.png)

*The per-code accuracy, size, and inference speed for each model. The error bars are 95% confidence intervals.
Results are means over five seeds except Llama with one seed, with paraphrased test names and perturbed numbers.
Inference was timed on one GPU for the deep models and on one CPU thread for TF-IDF.*

Per-observation means one prediction per lab observation, similar to micro accuracy. Per-code means one decision per
local code, no matter how many observation instances belong to that code.

- FHIR-MLM (200M parameters) scores 94% on codes and is 70x faster than Llama (8B parameters, 88.6%).
- FHIR-MLM can auto-map 98.5% of local codes with real institutional names at a 5% error budget, with the rest going
  to human review.
- Models trained on only one site's numbers use the reference range as a shortcut. For the four trained models,
  training on perturbed numbers recovers 94–99% of the per-observation accuracy lost on unfamiliar numbers.
- The five smaller open-weight models I tested were right less than 2% of the time when given examples in the prompt
  but no candidate codes.
- With the model, tokenizer, and observations held constant, the surrounding record adds 12.8 percentage points of
  per-code accuracy for FHIR-MLM. Per-code, part of the gap may be due to early stopping during training.

The main limitation is training and testing on a single site's data.

## Running the code

[REPRODUCING.md](REPRODUCING.md) explains how to obtain the data and run each step. It also lists the script behind each table
and figure.

This is research code. It is not intended for clinical use.

## Tests

```
pytest tests -m "not slow"
```

Most tests run on small synthetic inputs. Tests that need the data or the deep-models environment are skipped
without them. The slow tests rebuild a FHIR tokenizer or scan real evaluation outputs. Run
`python prep/0_install_resources.py` first to include the tests that need only the files in `resources/`.

## Citation

If you use this code, please cite the thesis:

```bibtex
@mastersthesis{chen2026mapping,
  author  = {Chen, Fenglin},
  title   = {Mapping Local Laboratory Codes to {LOINC} Using {FHIR} Patient Records},
  school  = {University of Waterloo},
  address = {Waterloo, ON, Canada},
  year    = {2026}
}
```

`CITATION.cff` has the same reference.

## Credits and licence

The FHIR-MLM tokenizer, data collator, and model code are Trevor Yu's (University of Waterloo) and are not
included. This repository is released under the Apache License 2.0 (see `LICENSE`), and `NOTICE` lists the
attributions.

PhysioNet distributes MIMIC-IV and MIMIC-IV on FHIR under the PhysioNet Credentialed Health Data License. If you
use them, cite the datasets and PhysioNet, as PhysioNet asks.

This material contains content from LOINC (http://loinc.org). LOINC is copyright © Regenstrief
Institute, Inc. and the Logical Observation Identifiers Names and Codes (LOINC) Committee and is
available at no cost under the license at http://loinc.org/license. LOINC® is a registered United
States trademark of Regenstrief Institute, Inc.
