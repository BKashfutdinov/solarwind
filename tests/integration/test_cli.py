import pytest

from solarwind.interfaces.cli.main import build_parser


@pytest.mark.parametrize("cmd", ["weather", "orbit", "plot2d", "plot3d"])
def test_cli_subcommand_help_exits_zero(cmd):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([cmd, "--help"])
    assert exc.value.code == 0


def test_cli_top_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_unknown_command_fails():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["bogus"])
    assert exc.value.code == 2
