# voicereg: how small can a speaker encoder be?

Cross-session speaker recognition in recorded classes, built on small, frozen,
pretrained encoders.

## Research question

**What is the smallest frozen pretrained encoder that can still re-identify a
person across separate sessions?** Model size is the primary variable. It is
measured here (parameters, MACs, CPU real-time factor, memory), not quoted from
papers: see [results/encoder_sizes.csv](results/encoder_sizes.csv).

## Hard constraints

- **Nothing is trained.** Encoders are downloaded pretrained and stay frozen.
  Everything above them is classical ML (scikit-learn, SciPy).
- **No labels.** No voice-to-person label is used at any stage: not in clustering,
  the registry, linking, threshold tuning or scoring.
- **Codes, not names.** People are opaque codes: `P001` for a professor, `S014`
  for a student.
- **Audio stays local.** So do the embeddings computed from it. Only aggregate
  metrics are committed.

## Pipeline

Speech detection (Silero VAD, also frozen) drops the non-speech. What remains is
cut into 3 s windows with a 1.5 s hop, and a frozen encoder turns each window
into a vector, once, in a local cache. Within a session, the windows are
clustered into anonymous voices, each summarised by its centroid. Sessions are
then walked in date order: each voice is matched against a registry holding only
earlier sessions, and is either linked to a known identity or added as a new
one. The voice that speaks most is taken to be a professor, and once the module
is known, its cohort can be used as a prior that narrows the candidates. The
match threshold is tuned on the earliest sessions, and the latest sessions are
held back to be scored once.

The only reference is the roster: which codes are enrolled in which module. It
tunes the threshold and scores the result by attendance, the sessions each code
was expected at. It never says whose voice is whose.

## Results so far

These are preliminary. They come from a pilot of 10 modules, with the threshold
tuned on 20 sessions and scored on the next 10. The held-back final sessions
have not been scored. The grid is 6 encoders x cohort prior on/off x 5
utterance-length caps, 60 cells in all:
[results/pilot10/experiments.csv](results/pilot10/experiments.csv), with the
differences between encoders in
[experiments_paired.csv](results/pilot10/experiments_paired.csv).

**This pilot does not establish any effect of encoder size or training corpus.**
Three pairs were compared, as paired differences in linking quality averaged
over the 10 settings. In the main interval, which resamples people, none
excludes 0 under every way of pairing classmates (explained below):

| Comparison | Difference | Resampling people (headline) | Resampling modules (check) |
|---|---:|---|---|
| **Size**: ecapa512 to ecapa1024, 2.4x, same corpus | +0.020 | [+0.005, +0.036], widest [-0.027, +0.068]: **not established** | [+0.008, +0.036]: excludes 0 |
| **Corpus**: resnet34 to resnet34-vox | +0.016 | [-0.000, +0.032]: **includes 0, not established** | [-0.011, +0.041]: **includes 0** |
| **Smallest to largest**: res2net to ecapa1024, 3.6x | +0.012 | [-0.005, +0.028]: **includes 0, not established** | [-0.009, +0.033]: **includes 0** |

The size effect within ECAPA has the best support: it excludes 0 when modules are
resampled, and when people are, except under the less favourable pairings of
classmates. That makes it worth testing on more data, not a finding.

| Encoder | Training data | Params | Linking quality |
|---|---|---:|---:|
| res2net | 3D-Speaker (Mandarin) | 4.03M | 0.343 |
| ecapa512 | VoxCeleb | 6.19M | 0.335 |
| resnet34 | 3D-Speaker (Mandarin) | 6.34M | 0.350 |
| eres2net | VoxCeleb | 6.61M | 0.351 |
| resnet34-vox | VoxCeleb | 6.63M | 0.366 |
| ecapa1024 | VoxCeleb | 14.66M | 0.355 |

*Linking quality* is `mean_jaccard_all_people`, averaged over the 10 cells of each
encoder. For each person on the roster, it is the overlap (Jaccard) between the
sessions they were expected at and the sessions their paired identity was heard
in, under the best one-to-one pairing, or 0 if they have none. It is averaged
over all 90 people: 78 students and 12 professors. 1 is perfect.

### How the intervals are computed

All are 95% percentile intervals from 2000 bootstrap draws.

- **Each cell** has its own interval, `jaccard_lo` to `jaccard_hi`, about 0.10
  wide. Do not compare encoders by whether these overlap: both encoders are scored
  on the same people, and that ignores it.
- **Differences are paired.** Each draw picks people once and scores both encoders
  on them.
- **The headline resamples people**, which treats them as independent. They are
  not: they share sessions. The robustness check therefore resamples the 10
  modules whole. Someone in several modules weighs the average of theirs. Ten
  modules are few, so these intervals are rough and may be too narrow.
- **Classmates are interchangeable.** 66 of the 90 people share their exact
  attendance with somebody, so which of them holds which score is arbitrary. This
  changes no average, but it does change a paired interval that resamples people.
  The main one matches classmates best to best, which makes it narrowest. The
  *widest* matches best to worst. A difference counts as established only if both
  exclude 0. Resampling modules is not affected.
- **Linking and thresholds are held fixed.** The intervals do not cover how much
  the result would change with other recordings of the same people.

### How far to trust this

- **There are only six encoders, and the overall trend depends on how it is
  measured.** Over the six averages, the correlation between linking quality and
  parameter count is r = +0.33 (p = 0.43), but by rank it is +0.89 (p = 0.03).
  Ranks treat all steps as equal, although four of the encoders lie between 6.2M
  and 6.6M. With the thresholds used before the collision budget took effect, the
  rank correlation was +0.60 (p = 0.24).
- **No effect is uniform across settings.** The size effect within ECAPA ranges
  from -0.020 to +0.053 (positive in 8 of 10) and the corpus effect from -0.008 to
  +0.044 (positive in 7). Single settings that exclude 0 mean little: there are 30
  of them. The two ResNet34 checkpoints also differ in toolkit, embedding dimension
  (192 and 256) and, by 5%, size.
- **The truth is attendance, not voices.** No labels were used at any stage, so
  there is no EER, precision or recall. Students who attend the same sessions
  cannot be told apart by this measure, and enrolment is not presence: someone
  absent or silent lowers it even when linking is perfect.
- **Voices are still split across identities.** The roster-based fragmentation
  rate is between 0.26 and 0.84.
- **Zero detected collisions means nothing here.** With S013 on the roster,
  attendance can prove none of the possible merges of two students, so these
  zeros are not a result. With S013 left out of the test, 32 of the 60 cells have
  at least one suspected collision and 14 have more than one (at most 4). See
  [Collisions](#collisions-proven-and-suspected).
- **Two columns are sanity checks, not evidence.** `professor_accuracy_roster`
  and `headcount_within_bound` also reached 1.0 on random input.

### Collisions: proven and suspected

A collision is two people merged into one identity. Detecting one rests on roster
attendance alone: nobody listened to the voices. Attendance reveals a merge when
an identity was heard in a set of sessions that no single person was expected at.
One participant, S013, is enrolled in all ten modules, so every set of sessions
fits S013, and the roster proves **0 of the 3003** possible merges of two
students.

The roster can therefore name codes to leave out of this one test
(`cover_test_exclude: [S013]`). They remain full members of their modules
everywhere else. Leaving out S013 raises the merges that attendance can reveal to
**557 of 2926 (19%)**. The exclusion is an explicit decision about one code, not a
rule about people who take many modules. The grid reports both counts:

- `n_collisions_detected` is the strict count. Nobody is excluded, and each one is
  proven.
- `n_collisions_suspected` leaves out the excluded codes. These are suspicions,
  not proof. **S013's own identity is expected to be flagged** once it has been
  linked across enough modules.

The threshold is tuned under a budget of suspected collisions (`--max-collisions`).
The default is 1, because S013's own identity can use one unit: a budget of 0
would penalise linking S013 correctly. The budget does not check which identity
used it. It applies to the tuning sessions only, so a cell can end with more
suspected collisions than its budget. In this pilot it changed the threshold in
12 of the 60 cells. Both counts miss the remaining merges, including every merge within one
module.

## How to run it

You need Python 3.11+, `ffmpeg` on the PATH if the recordings are video, and
your own recordings (see [Data availability](#data-availability)).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
bash scripts/install_encoders.sh    # WeSpeaker and 3D-Speaker at pinned commits

pytest                              # synthetic fixtures, no real audio needed
```

In the folder that `audio.sessions_dir` points to in the config, put two files:

```yaml
# sessions.yaml: one entry per recording
sessions:
  - session_id: M1_s01
    module_id: M1
    date: 2026-01-15
    audio_file: M1/s01.mp4   # relative to this file

# roster.yaml: codes only, anything else is rejected
modules:
  M1:
    professors: [P001]
    students: [S001, S002]
# cover_test_exclude: [S001]   # optional, see "Collisions" above
```

Then:

```bash
voicereg validate-data --config configs/default.yaml   # check files and speech content
voicereg extract --encoder res2net                     # embed once, into results/cache/
voicereg evaluate --encoder res2net                    # link and score one encoder
voicereg experiment                                    # the full grid
```

`--max-collisions 0,1,2,3` gives each cell of the grid one row per budget.

The pilot grid was run with `--encoders` to include `resnet34-vox`, which is not
in the default six.

`voicereg experiment --final` scores the held-back sessions. It is meant to be
run once, at the end.

## Data availability

**The recordings and the speaker embeddings are not distributed**, and neither
are the rosters.

- The recordings are of real classes, and a voice identifies the person
  speaking.
- Speaker embeddings are biometric templates. They exist to recognise a person
  again, so publishing them would let anyone check whether a given voice is in
  this dataset. Removing names does not change that.

The repository holds the code and the aggregate results: encoder sizes, pilot
metrics and the audio level of each recording. The pilot numbers therefore
cannot be reproduced from this repository alone, but the code runs on any
recordings laid out as above.

## Consent and ethics

- Participants consented to the study.
- No participant's name appears anywhere in the code or data in this repository.
- Identities are opaque codes. The loaders reject a roster entry that is not a
  code, and the error does not repeat the rejected value, in case it is a name.
- Talk-time is used internally to infer who is teaching. It is never reported.
