import pytest
from typer.testing import CliRunner

from voicereg.cli import app

runner = CliRunner()


@pytest.mark.parametrize("command", ["ingest", "link"])
def test_subcommand_runs(command: str) -> None:
    result = runner.invoke(app, [command])
    assert result.exit_code == 0
    assert "not implemented" in result.output
