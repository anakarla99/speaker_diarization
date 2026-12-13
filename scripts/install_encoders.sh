#!/usr/bin/env bash
# Install the encoder toolkits at pinned commits. Run from the repo root,
# inside the project's virtualenv, after `pip install -e ".[dev]"`.
set -euo pipefail

WESPEAKER_COMMIT=9fecd6cb4f47475d01761d87c826298dff4ef18c
THREED_SPEAKER_COMMIT=065629c313eaf1a01c65c640c46d77e61e9607b4

# WeSpeaker is not on PyPI. --no-deps: its CLI depends on whisper,
# transformers, s3prl, umap, hdbscan, ...; we import only its model classes
# (torch-only) and bypass its package __init__ (see encoders.py).
python -m pip install --no-deps \
  "wespeaker @ git+https://github.com/wenet-e2e/wespeaker.git@${WESPEAKER_COMMIT}"

# 3D-Speaker has no setup.py; use a pinned clone. Do NOT `pip install
# speakerlab`: that PyPI package is an unofficial fork.
if [ ! -d third_party/3D-Speaker ]; then
  git clone https://github.com/modelscope/3D-Speaker.git third_party/3D-Speaker
fi
git -C third_party/3D-Speaker fetch --quiet origin "${THREED_SPEAKER_COMMIT}" || true
git -C third_party/3D-Speaker checkout --quiet "${THREED_SPEAKER_COMMIT}"

echo "encoder toolkits installed"
