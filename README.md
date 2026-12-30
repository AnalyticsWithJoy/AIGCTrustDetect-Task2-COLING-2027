# Shared Task 2: LLM detection and reproducibility

This repository documents the locally selected candidate `task2_24dec17_13.zip`,
with 7,031 predictions. The participant must confirm this is the exact last file
uploaded to Codabench. `prediction.json` is byte-identical to that archive's result.

## Method

The final detector classifies one classical-language passage at a time with an
LLM and a frozen prompt optimized using official training data. Two optimization
rounds propose general instructions, evaluated on a source-group-disjoint
development subset. The selected prompt is frozen before held-out evaluation
and test inference. A statistical classifier was evaluated as a comparator;
it is not used to produce final test labels. No threshold gate, classifier
fallback, external task dataset, retrieval, or cross-passage comparison is used.

The exact model identifier, reasoning parameters, prompt, and sampling settings
remain in the executable scripts and frozen configuration files. The LLM is
proprietary: the use of a configurable API does not imply open model weights.

## Organizer review status

All four requested material categories are publicly accessible: reproducible
code, technical documentation, execution/selection records, and complete API logs.
The [original audit ZIP](organizer-audit.zip) also contains the unchanged source
snapshots, original provider details and endpoint-specific records. It opens
normally without a password. See [organizer access instructions](ORGANIZER_ACCESS.md)
and [provider disclosure](evidence/provider-disclosure.json).

All API request/response logs included here are byte-identical to the preserved
originals, including failed attempts and retries. They contain competition
passages; this repository is provided for competition review, not as an
unrestricted dataset release. Credentials are excluded. Companion JSON metadata
omits the provider endpoint and relocates historical local paths; all such changes
are listed in `evidence/publication-changes.json`. No historical API request or
response has been rewritten to imply a different provider.

## Contents

- `prediction.json` and `submission/`: exact locally selected results.
- `technical_report.pdf` and `.md`: method and reproduction overview.
- `scripts/`: portable source with recorded model/settings preserved.
- [`runs/task2-apo/`](runs/task2-apo/): prompt search, frozen prompt, evaluation results, full API logs and retries.
- `reports/`: statistical-classifier training/selection results.
- `evidence/`: official data hashes, grouped splits, API event counts and publication provenance.
- `package-manifest.json`: integrity hashes for the public files.
- [`organizer-audit.zip`](organizer-audit.zip): complete original audit, directly accessible.

## Replay recorded results without credentials

Python 3.10+ is required. These commands make no API calls:

```bash
python3 verify_package.py
python3 replay_predictions.py
```

Replay reconstructs all 7,031 labels from logged responses and checks exact byte
equality with the recorded prediction file. For full available input/prompt/label
checks, first obtain only the official datasets and rebuild training groups:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-api.txt
.venv/bin/python download_data.py
.venv/bin/python scripts/prepare_gpu_data.py --task 2
.venv/bin/python verify_package.py --full
```

The verifier checks the official data hashes, source-group separation, every
training/test request, optimizer feedback membership, selection scores, freeze
time, returned labels, retries and prediction ZIP. It also verifies the public provider disclosure against the original archived
metadata and checks the original frozen configuration hash. The complete original
verifier and endpoint-bearing records are available in `organizer-audit.zip`.

## Optional fresh inference

Configure `LLM_API_BASE_URL` with an endpoint that serves the exact recorded model
and supply `LLM_API_KEY` securely, or pass a key-file path. Then run:

```bash
.venv/bin/python fresh_inference.py --workers 32 --key-file /path/to/your/key
```

Fresh calls incur API usage and may yield different labels because the service is
stochastic and model aliases can change. The original outputs are never replaced.
Exact generation parameters remain in source/configuration; the endpoint is
runtime-configurable. Up to 32 independent calls run concurrently. Timeout-only
retries preserve the prompt and generation settings.

## Optional prompt-search reproduction

After preparing official data and credentials, use a new run directory:

```bash
mkdir -p reports
.venv/bin/python scripts/task2_apo_xhigh.py optimize --run runs/fresh-optimization --workers 32 --key-file /path/to/your/key
```

The saved statistical comparator and original training scripts are included.
The new search may select different instructions; do not overwrite the preserved
prompt when reproducing the recorded submission. No new inference or fitting
was performed to prepare these sharing materials.

## Official data

- [Task and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2)
- [Training data](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json)
- [Test data](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_test.json)

The downloader verifies the original file hashes. Audit evidence establishes
which inputs and parameters were supplied by the client; it cannot independently
inspect a proprietary provider's internal implementation or pretraining corpus.
