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
  ingest.py     load sessions and roster, chronological splits
  encoders.py   frozen encoder zoo + SIZE MEASUREMENT
  vad.py        frozen speech detection (Silero), cached masks
  extract.py    windowing and cached embedding extraction
  session.py    within-session clustering -> centroids
  registry.py   Identity, Registry, persistence
  matching.py   open-set matching, threshold, cohort constraint
  roles.py      talk-time role inference, retrospective re-linking
  verify.py     look up or listen to voices; the pipeline never reads it
  evaluate.py   roster-based metrics, collisions, threshold sweep
  intervals.py  resampled confidence intervals, paired encoder differences
  folds.py      rolling-origin cross-validation of the threshold
  experiment.py grid runners
  growth.py     before/after adding modules: same people, same sessions
  cli.py        the `voicereg` command

## Methodology
- LABEL-FREE throughout. Nothing in clustering, the registry, linking,
  threshold selection or scoring may consume a voice-to-person label.
  So there is no precision, recall or EER: they would need one.
- The only reference is the ROSTER: which codes are enrolled in which
  module. It tunes the threshold and scores the result, through
  attendance alone, and never says whose voice is whose.
- Splits are chronological WITHIN each module: bootstrap (first ~60%),
  validation (~20%), final (latest ~20%). The same people recur across
  splits, as they would in use. Never shuffle them.
- Threshold tuned on the bootstrap split: the best mean Jaccard among
  thresholds that stay within a budget of SUSPECTED collisions
  (`max_collisions`, default 0). Validation is scored. Final is held
  back and scored ONCE (`--final`, which tunes on bootstrap + validation).
- Every experiment walks sessions in date order from an empty registry.
  Nothing decided for a session is revised later.
- Re-linking is a separate ARM: one `relink_history()` round on a copy of
  the registry, after the walk. Its threshold comes from the tuning
  sessions. Always report it beside "as linked", fragmentation and
  suspected collisions both, never as a replacement.
- Report linking quality (mean Jaccard), fragmentation and collisions
  together, never one number alone. Keep proven collisions apart from
  suspected ones, which leave out the roster's `cover_test_exclude`.
  Zero proven collisions is not evidence of none.
- Report bootstrap intervals. Compare encoders by PAIRED differences on
  the same resampled people, with resampled modules as the robustness
  check. If an interval includes 0, say the difference is not established.
- Cross-validate the threshold with ROLLING ORIGINS only: tune on each
  module's first k sessions, score the next. Never plain k-fold, and
  never with the final split. Report the spread next to the bootstrap:
  folds vary threshold and sessions, the bootstrap varies people.
- `references/` is a lookup key for a human, never a pipeline input.
- Adding modules asks TWO questions, never one difference of headlines:
  (a) `voicereg growth`: the old people on the old sessions, walked without
  and with the new modules, paired by person; (b) `voicereg experiment` on
  the larger dataset, a new headline that replaces the old one. Keep the
  tuning rule (cover_test_exclude) the same on both sides of (a).

## Style
Python 3.11, type hints, pathlib, dataclasses. Small pure functions.
pytest with synthetic fixtures so tests run without real audio.
No notebooks except the final analysis.