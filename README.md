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

## Results so far

These are preliminary. They come from a pilot of 10 modules, with the threshold
tuned on 20 sessions and scored on the next 10. The held-back final sessions
have not been scored. The grid is 6 encoders x cohort prior on/off x 5
utterance-length caps, 60 cells in all:
[results/pilot10/experiments.csv](results/pilot10/experiments.csv).

**In this pilot, size explains little of the linking quality.** Parameters span
a 3.6x range (4.0M to 14.7M). Across the 60 cells, their correlation with
linking quality is **r = +0.08**. Changing the training corpus of one
architecture at nearly the same size (ResNet34, from Mandarin 3D-Speaker data to
VoxCeleb) moves linking quality by **+0.020** on average. Going from the smallest
encoder to the largest moves it by +0.004.

| Encoder | Training data | Params | Linking quality |
|---|---|---:|---:|
| res2net | 3D-Speaker (Mandarin) | 4.03M | 0.357 |
| ecapa512 | VoxCeleb | 6.19M | 0.346 |
| resnet34 | 3D-Speaker (Mandarin) | 6.34M | 0.350 |
| eres2net | VoxCeleb | 6.61M | 0.351 |
| resnet34-vox | VoxCeleb | 6.63M | 0.370 |
| ecapa1024 | VoxCeleb | 14.66M | 0.361 |

*Linking quality* is `mean_jaccard_matched`, averaged over the 10 cells of each
encoder. It is the overlap between the sessions an identity was heard in and the
sessions a person on the roster attended, under the best one-to-one pairing.
1 is perfect.

How far to trust this:

- **There are only six encoders.** The 60 cells reuse the same 10 scored
  sessions, so they are not independent. Correlating the six encoder averages
  instead gives r = +0.26, which six points cannot tell apart from zero.
- **The corpus effect is not uniform.** It ranges from -0.005 to +0.050 across
  the 10 settings and is clearly positive in 7. The two ResNet34 checkpoints
  also differ in toolkit, embedding dimension (192 and 256) and, by 5%, size.
- **The truth is attendance, not voices.** Nothing is hand-tagged yet, so the
  precision, recall, EER and role-accuracy columns are empty. Students who
  attend the same sessions cannot be told apart by this measure.
- **Voices are still split across identities.** The roster-based fragmentation
  rate is between 0.26 and 0.81. No collisions were detected, but that check
  misses any merge of two people from the same module.
- **Two columns are sanity checks, not evidence.** `professor_accuracy_roster`
  and `headcount_within_bound` also reached 1.0 on random input.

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
```

Then:

```bash
voicereg validate-data --config configs/default.yaml   # check files and speech content
voicereg extract --encoder res2net                     # embed once, into results/cache/
voicereg evaluate --encoder res2net                    # link and score one encoder
voicereg experiment                                    # the full grid
```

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
