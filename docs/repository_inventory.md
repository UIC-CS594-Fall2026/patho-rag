# Repository file decisions

This checkpoint preserves the implementation and its experimental evidence.
It does not delete completed local experiments or claim the submission is
finished.

| Location | Decision | Reason |
| --- | --- | --- |
| `README.md` | Keep and update | Entry point, team, architecture, commands, evaluation status and eventual video link. |
| `AI_USAGE.md` | Add | Required tool/task/code/verification disclosure, including substantial implementation assistance. |
| `.env.example` | Add with empty values | Documents configuration without credentials. |
| `.gitignore` | Keep, extend secret/desktop exclusions | Protect local environment variants and generated artifacts. |
| `requirements.txt` | Keep unchanged | Pinned dependencies recorded in the frozen system. |
| `configs/frozen_system_v1.json` | Keep unchanged | Historical configuration and integrity record; its pre-test state describes the freeze event. |
| `configs/dataset_source.json` | Add | Original public dataset revision, filenames, sizes and checksums; no image bytes. |
| `scripts/prepare_training_records.py`, `setup_qdrant.py` | Keep | Original Q/A grouping and vector-store preparation. |
| `scripts/sample_retrieval.py`, `embed_and_retrieve.py` | Keep | Functional sample and full PLIP baseline used in the comparisons. |
| `scripts/compare_retrieval.py`, `compare_multiview.py` | Keep | Reproduce the six documented retrieval approaches and selected representation. |
| `scripts/retrieve_image.py`, `describe_image.py` | Keep unchanged | Actual single-image inference and demonstration entry points. |
| `scripts/demo_web.py`, `web_demo/` | Add | Local walkthrough website that calls the existing inference CLIs and displays verified results. |
| `scripts/review_multiview.py`, `evaluate_full_validation.py` | Keep | Review-pool preparation and explicit-label metric calculation. |
| `scripts/compare_generation.py`, `evaluate_generation.py`, `score_generation.py` | Keep | Five-image pilot and verified 50-image baseline comparison. |
| `scripts/collect_test_responses.py` | Add | Frozen 300-image paired collection and verification. |
| `scripts/judge_test_descriptions.py` | Add | Reproduces the documented provisional semantic evaluation. |
| `scripts/evaluate_description_reader.py` | Add | Preserves the failed validation pilot and its exact reader/scorer. |
| `scripts/evaluate_test_reader.py` | Add | Accepted AI-extraction evaluation, resume controls and deterministic metrics. |
| `scripts/data_audit/` | Add source copies | Cleaning/audit code was previously hidden inside ignored outputs; preserve it with relocated paths. |
| `tests/` | Keep and add current tests | Offline checks for isolation, scoring, completion, reuse, quotas and retries. |
| `docs/` experiment/protocol reports | Keep | Explain baselines, failures, limitations and how results were obtained. |
| `results/` | Keep small summaries and provenance | Readers can inspect reported figures without downloading raw runs. Provisional results are labeled. |
| `data/README.md` | Keep | Dataset shape, cleaning decisions and inspection findings. |
| Other `data/` contents | Keep locally, exclude from Git | Original/cleaned Parquet, images, model weights, databases, arrays, raw requests, judgments, galleries, logs and backups. |
| `.env` and environment variants | Keep locally, exclude from Git | API credentials. |
| `.venv/`, Python caches and desktop metadata | Exclude from Git | Recreated environment and machine-generated files. |
| Video recording and final link | Later step | Prepare and record the running implementation after the final result set is settled. |

No existing tracked implementation file is removed. Baselines, unsuccessful
evaluators and historical protocols remain because they explain the result
selection and limitations. They are distinguished from the selected inference
path in the README rather than deleted to make the repository look simpler.

The project source is organized under `scripts/`, configuration under `configs/`,
documentation under `docs/`, tests under `tests/`, and small exports under
`results/`. The 8+ GB local data workspace and environment stay outside Git.
Full API payloads and provider responses are not staged as submission files.
