# FHIR-MLM-LOINC-Normalization

[![tests](https://github.com/f73chen/FHIR-MLM-LOINC-Normalization/actions/workflows/tests.yml/badge.svg)](https://github.com/f73chen/FHIR-MLM-LOINC-Normalization/actions/workflows/tests.yml)

This is the code for the MASc thesis *Mapping Local Laboratory Codes to LOINC Using FHIR Patient Records* by
Fenglin (Grace) Chen (University of Waterloo, 2026). To run it, see [REPRODUCING.md](REPRODUCING.md).

## The problem

Labs often record test results using local codes. The results can be exchanged between hospitals, used to develop
machine learning models, and pooled for research when coded using an interoperability standard like LOINC® (Logical
Observation Identifiers Names and Codes). Before the LOINC standard was released in 1995, there was no universal
vocabulary for lab tests, and each lab created its own local codes. For example, one lab labels serum sodium as
"C1231" while another lab calls it "SNA" ([McDonald et al., 2003](https://doi.org/10.1373/49.4.624)). Mapping local
codes to LOINC is mostly slow and expensive manual work.

## The approach

The machine learning task is: given a patient's medical record, hide every lab test's local code, and predict the
hidden code as the best-fitting LOINC code. I compared a Fast Healthcare Interoperability Resources (FHIR)-pretrained
encoder (FHIR-MLM), BioClinical ModernBERT, Llama-3.1-8B-Instruct, and a single-observation TF-IDF (Term
Frequency–Inverse Document Frequency) baseline, on the MIMIC-IV dataset in FHIR format. The main contribution is
measuring the effect of using patient history for LOINC mapping. Existing automated LOINC mapping methods mostly use
the test name or aggregate statistics alone. Although LLMs like ChatGPT are powerful, in
[one study](https://doi.org/10.2196/92499) they only achieved up to 24% accuracy when mapping MIMIC-IV test names
with a few examples in the prompt.

One of the main challenges is test names, numbers, and units changing between sites, so I varied them in both
training and test, and standardized units. To simulate other sites, I replaced descriptions with paraphrases, real
institutional names, or nothing, and shifted numbers by published inter-lab variations.

## Results

Per-observation means one prediction per lab observation, similar to micro accuracy. Per-code means one decision per
local code, no matter how many observation instances belong to that code.

- With the model, tokenizer, and observations held constant, the surrounding record adds 12.8 percentage points of
  per-code accuracy for FHIR-MLM. Per-code, part of the gap may be due to early stopping during training.
- Models trained on only one site's numbers use the reference range as a shortcut. For the four trained models,
  training on perturbed numbers recovers 94–99% of the per-observation accuracy lost on unfamiliar numbers.
- FHIR-MLM can auto-map 98.5% of local codes with real institutional names at a 5% error budget, with the rest going
  to human review.

The main limitation is training and testing on a single site's data.

![Summary of the thesis: the task, the simulated sites, and the three main results listed above](docs/thesis_summary.png)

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
