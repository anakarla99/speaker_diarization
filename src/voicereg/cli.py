"""Command-line entry point: `voicereg <subcommand>`."""

from __future__ import annotations

from pathlib import Path

import typer

from voicereg.config import DEFAULT_CONFIG, load_settings

app = typer.Typer(help="Voice registry: cross-session speaker recognition.", no_args_is_help=True)

verify_app = typer.Typer(help="Ground truth beyond the roster.", no_args_is_help=True)
app.add_typer(verify_app, name="verify")

NOT_IMPLEMENTED = "not implemented"
LOW_RETAINED = 0.20  # below this share of kept windows, a recording is suspect


def _check_device(device: str) -> None:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unknown device {device!r}; use auto, cpu or cuda")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@app.command()
def ingest() -> None:
    """Load sessions, enrolment clips and the VoxCeleb subset."""
    typer.echo(NOT_IMPLEMENTED)


@app.command("validate-data")
def validate_data_command(
    vad: bool = typer.Option(True, "--vad/--no-vad",
                             help="Also check how much of each recording is speech."),
    low: float = typer.Option(LOW_RETAINED, min=0, max=1,
                              help="Flag sessions that keep less than this share of their windows."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Check the YAML files and every recording, before spending GPU time.

    The first time, speech detection reads each recording in full (CPU only).
    It is cached, and extraction reuses it.
    """
    from voicereg import extract as ext
    from voicereg.ingest import load_sessions_index, validate_data

    try:
        settings = load_settings(config)
        sessions_yaml = settings.sessions_dir / "sessions.yaml"
        validate_data(sessions_yaml, settings.sessions_dir / "roster.yaml")
        sessions = load_sessions_index(sessions_yaml)
        params = ext.WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"validate-data failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"sessions.yaml and roster.yaml agree ({len(sessions)} sessions).")

    broken = [s.session_id for s in sessions if not s.audio_path.is_file()]
    for session_id in broken:
        typer.echo(f"{session_id}: AUDIO FILE MISSING")
    flagged: list[str] = []
    if vad:
        vad_dir = ext.vad_folder(settings.cache_dir)
        present = [s for s in sessions if s.audio_path.is_file()]
        for meta, kept in ext.retained_fractions(present, params, vad_dir):
            if isinstance(kept, Exception):
                broken.append(meta.session_id)
                typer.echo(f"{meta.session_id}: UNREADABLE: {kept}")
                continue
            if kept < low:
                flagged.append(meta.session_id)
            typer.echo(f"{meta.session_id}: retained_fraction {kept:.3f}"
                       + ("  <-- LOW" if kept < low else ""))
        typer.echo(f"{len(flagged)} of {len(present)} sessions keep less than {low:.0%} of their windows"
                   + (f": {', '.join(flagged)}" if flagged else "."))
        if flagged:
            typer.echo(f"Listen to them before extracting. If you replace a recording, delete its "
                       f"mask in {vad_dir} first.")
    if broken:
        typer.echo(f"validate-data failed: missing or unreadable audio for {', '.join(broken)}",
                   err=True)
        raise typer.Exit(1)


@app.command()
def extract(
    encoder: str = typer.Option(..., help="Encoder name, e.g. cam++, ecapa512, res2net."),
    sessions: str = typer.Option("all", help='"all" or comma-separated session ids.'),
    device: str = typer.Option("auto", help="auto, cpu or cuda."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Drop non-speech, embed the rest with one encoder and cache the result."""
    from voicereg import encoders as enc
    from voicereg import extract as ext
    from voicereg.ingest import load_sessions_index

    try:
        _check_device(device)
        settings = load_settings(config)
        name = enc.resolve_name(encoder)
        index = load_sessions_index(settings.sessions_dir / "sessions.yaml")
        chosen = ext.select_sessions(index, sessions)
        device = _resolve_device(device)
        run = ext.extract_sessions(
            chosen, name,
            lambda: enc.load_encoder(name, device=device, models_dir=settings.models_dir),
            ext.WindowParams(settings.window_s, settings.hop_s, settings.min_speech), settings.cache_dir, device,
        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        typer.echo(f"extract failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    for s in run.sessions:
        source = "cache" if s.from_cache else "extracted"
        typer.echo(f"{s.session_id}: {len(s.embeddings)} windows ({s.retained_fraction:.0%} kept), "
                   f"{s.extract_s:.2f} s on {s.device} ({source})")
    n_new = len(run.sessions) - run.n_cached
    typer.echo(f"Total wall-clock extraction time: {run.wall_s:.2f} s "
               f"({name}: {n_new} extracted, {run.n_cached} from cache; "
               f"includes {run.encoder_load_s:.2f} s loading the encoder)")
    if run.n_cached:
        devices = "+".join(sorted({s.device for s in run.sessions}))
        typer.echo("Extraction time as first measured, without encoder loading: "
                   f"{sum(s.extract_s for s in run.sessions):.2f} s on {devices}")


@app.command()
def link() -> None:
    """Cluster a session and match its voices against the registry."""
    typer.echo(NOT_IMPLEMENTED)


@verify_app.command("auto")
def verify_auto(
    encoder: str = typer.Option("cam++", help="Encoder whose cached voices are labelled."),
    margin: float = typer.Option(0.10, help="Required lead over the second-nearest person."),
    min_similarity: float = typer.Option(0.50, help="Required similarity to the nearest person."),
    device: str = typer.Option("auto", help="auto, cpu or cuda."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Find the voices nearest to a reference clip, e.g. to look up your own
    identity. A lookup only: no other command reads its result."""
    from voicereg import encoders as enc
    from voicereg import verify as ver
    from voicereg.extract import WindowParams
    from voicereg.ingest import load_sessions_index

    try:
        _check_device(device)
        settings = load_settings(config)
        name = enc.resolve_name(encoder)
        params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
        index = load_sessions_index(settings.sessions_dir / "sessions.yaml")
        files = ver.find_references(settings.references_dir)
        voices = {m.session_id: ver.load_voices(m.session_id, name, params, settings.cache_dir)
                  for m in index}
        missing = [s for s, v in voices.items() if v is None]
        if len(missing) == len(voices):
            raise ValueError(f"nothing extracted yet; run: voicereg extract --encoder {name}")
        device = _resolve_device(device) if files else "cpu"
        refs = ver.reference_vectors(
            files, name,
            lambda: enc.load_encoder(name, device=device, models_dir=settings.models_dir),
            params, settings.cache_dir, device,
        )
        labels = [row for v in voices.values() if v is not None
                  for row in ver.auto_label(name, v.centroids, refs, min_similarity, margin)]
        out = settings.results_dir / "auto_labels.csv"
        ver.write_auto_labels(out, name, labels)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        typer.echo(f"verify auto failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    if missing:
        typer.echo(f"Skipped, not extracted with {name}: {', '.join(missing)}")
    if not refs:
        typer.echo("No usable references found, so no voice was labelled.")
    n_labelled = sum(bool(row.label) for row in labels)
    typer.echo(f"{n_labelled} of {len(labels)} voices labelled, using references for "
               f"{len(refs)} people. Written to {out}")


@verify_app.command("pairs")
def verify_pairs(
    n: int = typer.Option(100, min=1, help="Pairs to ask in this sitting."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Listen to the links evaluation could not settle: same person or not?"""
    from functools import lru_cache

    from voicereg import verify as ver
    from voicereg.extract import WindowParams
    from voicereg.ingest import load_sessions_index

    try:
        settings = load_settings(config)
        queue_csv = settings.results_dir / "ambiguous_links.csv"
        if not queue_csv.exists():
            raise ValueError(f"{queue_csv} not found; `voicereg evaluate` has to write it first")
        out = settings.results_dir / "verified_pairs.csv"
        queue = ver.read_queue(queue_csv)
        todo = ver.prioritise(queue, ver.answered_pairs(out), n)
        if not todo:
            typer.echo("Nothing left to verify.")
            return
        sessions = {m.session_id: m
                    for m in load_sessions_index(settings.sessions_dir / "sessions.yaml")}
        params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)

        @lru_cache(maxsize=None)
        def voices_of(encoder: str, session_id: str):
            return ver.load_voices(session_id, encoder, params, settings.cache_dir)

        answered = ver.verify_pairs(
            todo, sessions, voices_of, out, ver.play_audio,
            lambda q: typer.prompt(q, default="", show_default=False, prompt_suffix=""),
            typer.echo,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        typer.echo(f"verify pairs failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    left = len(ver.prioritise(queue, ver.answered_pairs(out), len(queue)))
    typer.echo(f"{answered} answered, {left} left. Run again to continue. Saved in {out}")


@app.command()
def evaluate(
    encoder: str = typer.Option("cam++", help="Encoder whose cached voices are evaluated."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Link the bootstrap and validation sessions and score them against the
    roster. The final split is held back and never touched here."""
    from voicereg import evaluate as ev
    from voicereg import verify as ver
    from voicereg.encoders import resolve_name
    from voicereg.extract import WindowParams
    from voicereg.ingest import load_roster, load_sessions_index, make_splits, validate_data
    from voicereg.roles import SessionInput

    try:
        settings = load_settings(config)
        name = resolve_name(encoder)
        params = WindowParams(settings.window_s, settings.hop_s, settings.min_speech)
        sessions_yaml = settings.sessions_dir / "sessions.yaml"
        roster_yaml = settings.sessions_dir / "roster.yaml"
        validate_data(sessions_yaml, roster_yaml)
        roster = load_roster(roster_yaml, sessions_yaml)
        splits = make_splits(load_sessions_index(sessions_yaml))
        metas = sorted([*splits.bootstrap, *splits.validation], key=lambda m: (m.date, m.session_id))
        voices = {m.session_id: ver.load_voices(m.session_id, name, params, settings.cache_dir)
                  for m in metas}
        missing = [sid for sid, v in voices.items() if v is None]
        if missing:
            raise ValueError(f"not extracted with {name}: {', '.join(missing)}; "
                             f"run: voicereg extract --encoder {name}")
        history = [SessionInput(m.session_id, m.module_id, tuple(voices[m.session_id].centroids))
                   for m in metas]
        told_apart = ev.roster_discriminability(roster, list(voices))
        arms = ev.cohort_ablation(history, roster)
        out = settings.results_dir / "evaluation" / name
        ev.write_sweep(out / "sweep.csv", arms)
        ev.write_summary(out / "summary.csv", arms)
        ev.plot_sweep(out / "sweep.png", arms, title=f"Threshold sweep, {name}")
        main = arms["with cohort"]
        queue = ev.ambiguous_links(main.run, roster, name, main.threshold)
        ver.write_queue(settings.results_dir / "ambiguous_links.csv", queue)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        typer.echo(f"evaluate failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"{len(metas)} sessions (bootstrap + validation); {len(splits.final)} held back")
    typer.echo(f"Roster: {told_apart.n_unique} of {told_apart.n_people} people have a unique "
               f"attendance signature; {told_apart.detectable_merges:.0%} of possible collisions "
               "would be detectable")
    if roster.cover_test_exclude:
        typer.echo(f"Without {', '.join(sorted(roster.cover_test_exclude))} in the covering test: "
                   f"{told_apart.suspectable_merges:.0%}, as suspicions, not proof")
    typer.echo(ev.format_summary(arms))
    typer.echo(f"Written to {out}. {len(queue)} links queued for `voicereg verify pairs`.")


FINAL_WARNING = """\
#############################################################
#  FINAL RUN: scoring the held-back, most recent sessions.  #
#                                                           #
#  This is done ONCE. If any threshold, setting or encoder  #
#  is changed after seeing these numbers, they stop being   #
#  a test and cannot be reported as one.                    #
#############################################################"""


def _parse_budgets(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts or not all(p.isdecimal() for p in parts):
        raise ValueError(f"--max-collisions must be whole numbers like 0,1,2,3, got {text!r}")
    return list(dict.fromkeys(int(p) for p in parts))


@app.command()
def experiment(
    final: bool = typer.Option(False, "--final", help="Score the held-back sessions. ONCE."),
    encoders: str = typer.Option("", help="Comma-separated names; default: the six of the grid."),
    max_collisions: str = typer.Option(
        "0", help="Comma-separated budgets: suspected merges tolerated while tuning the threshold. "
                  "One row per value. Default: evaluate.DEFAULT_MAX_COLLISIONS."),
    device: str = typer.Option("auto", help="auto, cpu or cuda; only for missing embeddings."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="YAML config file."),
) -> None:
    """Run the grid: encoder x cohort prior x utterance length cap x collision budget."""
    import logging

    from voicereg import encoders as enc
    from voicereg import experiment as ex
    from voicereg.extract import WindowParams
    from voicereg.ingest import load_roster, load_sessions_index, make_splits, validate_data

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("voicereg.experiment").setLevel(logging.INFO)
    if final:
        typer.secho(FINAL_WARNING, fg="red", bold=True, err=True)
    try:
        _check_device(device)
        settings = load_settings(config)
        names = [enc.resolve_name(n) for n in encoders.split(",") if n.strip()]
        names = list(dict.fromkeys(names)) or list(ex.GRID_ENCODERS)
        budgets = _parse_budgets(max_collisions)
        sessions_yaml = settings.sessions_dir / "sessions.yaml"
        roster_yaml = settings.sessions_dir / "roster.yaml"
        validate_data(sessions_yaml, roster_yaml)
        splits = make_splits(load_sessions_index(sessions_yaml))
        out = settings.results_dir / ("experiments_final.csv" if final else "experiments.csv")
        device = _resolve_device(device)
        rows = ex.run_grid(
            names, splits, load_roster(roster_yaml, sessions_yaml),
            sizes_csv=settings.results_dir / "encoder_sizes.csv",
            out_csv=out, params=WindowParams(settings.window_s, settings.hop_s, settings.min_speech),
            cache_dir=settings.cache_dir, device=device, final=final, max_collisions=budgets,
            load_encoder=lambda n: enc.load_encoder(n, device=device, models_dir=settings.models_dir),
        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        typer.echo(f"experiment failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    if not final:
        typer.echo(f"{len(splits.final)} most recent sessions held back: not extracted, not scored.")
    typer.echo(f"{len(rows)} cells written to {out}")


@app.command()
def growth(
    before: Path = typer.Option(..., help="Config of the dataset BEFORE the new modules."),
    encoders: str = typer.Option("", help="Comma-separated names; default: the six of the grid."),
    max_collisions: int = typer.Option(0, min=0, help="Suspected merges tolerated while tuning."),
    device: str = typer.Option("auto", help="auto, cpu or cuda; only for missing embeddings."),
    config: Path = typer.Option(DEFAULT_CONFIG, help="Config of the dataset AFTER; results go "
                                                     "to its results_dir."),
) -> None:
    """Does more data help the people already there? Scores before's people
    on before's sessions, walked without and with the new modules.

    The larger population is scored by `voicereg experiment` on the after
    config: a new headline, not a difference from the old one.
    """
    import logging

    from voicereg import encoders as enc
    from voicereg import experiment as ex
    from voicereg import growth as gr
    from voicereg.extract import WindowParams
    from voicereg.ingest import load_roster, load_sessions_index, make_splits, validate_data

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("voicereg.growth").setLevel(logging.INFO)
    try:
        _check_device(device)
        names = [enc.resolve_name(n) for n in encoders.split(",") if n.strip()]
        names = list(dict.fromkeys(names)) or list(ex.GRID_ENCODERS)
        datasets = []
        for path in (before, config):
            folder = load_settings(path).sessions_dir
            validate_data(folder / "sessions.yaml", folder / "roster.yaml")
            datasets.append(gr.Dataset(make_splits(load_sessions_index(folder / "sessions.yaml")),
                                       load_roster(folder / "roster.yaml", folder / "sessions.yaml")))
        settings = load_settings(config)
        out = settings.results_dir / "growth.csv"
        device = _resolve_device(device)
        rows = gr.run_growth(
            names, *datasets, out_csv=out, budget=max_collisions,
            params=WindowParams(settings.window_s, settings.hop_s, settings.min_speech),
            cache_dir=settings.cache_dir, device=device,
            load_encoder=lambda n: enc.load_encoder(n, device=device, models_dir=settings.models_dir),
        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        typer.echo(f"growth failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"{len(rows)} cells written to {out}, with _paired, _groups and _power next to it")


if __name__ == "__main__":
    app()
