# Voice registry: cross-session speaker recognition with minimal encoders

## What this system does
Given recordings of class sessions, with no labels:
1. Cluster the voices in each session (anonymous, unsupervised)
2. Store each voice as a vector in a persistent REGISTRY
3. When a new session arrives, match its voices against the registry:
   someone known, or someone new?
4. Infer role from talk-time: the dominant speaker is the professor
5. Use the module cohort as a prior — once the professor is known,
   the module is known, so only that module's students are candidates

## Research question
What is the SMALLEST frozen pretrained encoder that can still re-identify
a person across separate sessions? Model size is the primary variable.

## Hard constraints
- NOTHING is trained. Encoders are downloaded pretrained and frozen.
- Everything above the encoder is classical ML (scikit-learn, scipy).
- Identities are CODES (P001, S014). No participant name ever appears
  in code, data files, output, figures or logs.
- Raw audio never leaves local disk. Neither do derived vectors: speaker
  embeddings are biometric templates. Only aggregate metrics are committed.
- Embeddings are extracted ONCE and cached. Every experiment reads cache.
- Talk-time is used internally to infer role. It is never an output.

## Glossary — use these words consistently
- **window**: 3.0s of audio, 1.5s hop; the unit the encoder consumes
- **centroid**: mean of the windows of one voice in one session
- **identity**: a person in the registry, with one or more centroids
- **registry**: the persistent store of identities across all sessions
- **cohort**: the set of identities known to attend a given module
- **collision**: two different people merged into one identity (fatal)
- **fragmentation**: one person split across several identities (recoverable)

## Module map
src/voicereg/
  config.py     settings, paths, window params, encoder list
  ingest.py     load sessions, enrolment clips, VoxCeleb subset
  encoders.py   frozen encoder zoo + SIZE MEASUREMENT
  extract.py    windowing and cached embedding extraction
  session.py    within-session clustering -> centroids
  registry.py   Identity, Registry, persistence
  matching.py   open-set matching, threshold, cohort constraint
  roles.py      talk-time role inference, retrospective re-linking
  verify.py     pair-verification CLI for building ground truth
  evaluate.py   linking metrics, collision/fragmentation, ROC
  experiment.py grid runners

## Methodology
- Threshold tuned on VoxCeleb + earliest sessions. Latest sessions held
  back and scored ONCE.
- Splits grouped by session AND by speaker. No voice on both sides.
- Report precision/recall separately, plus collision and fragmentation
  rates. Never a single accuracy number.

## Style
Python 3.11, type hints, pathlib, dataclasses. Small pure functions.
pytest with synthetic fixtures so tests run without real audio.
No notebooks except the final analysis.