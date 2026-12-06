# Frozen system v1

This is the historical freeze record. Later test collection and evaluation
are described in [test evaluation status](test_evaluation_status.md). The
configuration's pre-test state is preserved rather than rewritten after the
experiments.

The system is frozen at source commit
`fd9db19776ad34b8d32c179e8caa91d12488dc37` for the later final evaluation.
The exact configuration and SHA-256 hashes are recorded in
[`configs/frozen_system_v1.json`](../configs/frozen_system_v1.json).

| Component | Frozen choice |
| --- | --- |
| Input | One pathology image, with no user question |
| Training corpus | 2,599 unique images and 17,971 original cleaned Q/A pairs |
| Embedding model | BiomedCLIP, revision `9f341de24bfb00180f1b847274256e9b65a3a32e` |
| Views | One complete padded image and three geometric local crops, each 224 x 224 |
| Vector representation | Four normalized 512-dimensional vectors per image |
| Database | Existing local Qdrant collection `pathvqa_train_biomedclip_global_local_v1` |
| Retrieval score | Equal weighting of whole-image cosine and mean best local-crop cosine |
| Results | Five distinct original training images with their original Q/A |
| Generator | `gemini-3.5-flash-lite` |
| Generation settings | Temperature 0, one candidate, minimal thinking, 768-token output cap |
| Generator image | Complete EXIF-oriented RGB PNG, with no resize or crop |
| Generator context | Original Q/A text grouped by reference; reference images are not uploaded |
| Prompt | Exact current system and user prompts, copied into the configuration |

The freeze records the code, dependencies, model checkpoint, training records,
stored vector artifacts and preprocessing. The live collection's training
payloads and vectors were checked against those artifacts. Gemini is hosted
by Google: the model ID and request settings are fixed here, and the model
version reported by future responses must also be recorded.

This is a configuration record, not a change to the embedding, retrieval or
generation implementation. Before a later evaluation, compare the recorded
hashes with the local files. Any intended system change should receive a new
version rather than rewriting this freeze or the existing experiment results.

The local backup is `data/experiment_archive/frozen_system_v1.zip`, containing
the freeze files and code snapshots. Large data and model files remain in
their existing locations and are identified by hashes.

No final test sample was selected and no test retrieval or generation was run
as part of freezing. The final evaluation protocol remains to be settled after
the user's questions. No API requests, Git commit or push were performed.
