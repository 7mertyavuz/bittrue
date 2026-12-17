import json
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from bittrue.cli import main
from bittrue.parity import run_cpp_parity
from bittrue.svg import render_svg
from bittrue.sweep import SweepPoint, demo_sweep, pareto_frontier


def test_frontier_dominance_and_ties():
    sample = demo_sweep()[0]
    points = [SweepPoint(sample.formats, cost, error, sample.metrics)
              for cost, error in [(2, 4), (2, 3), (1, 5), (3, 3), (2, 3), (4, 2)]]
    assert pareto_frontier(points) == [points[i] for i in (2, 1, 4, 5)]
    assert not pareto_frontier([])


def test_svg_is_xml_and_escapes_title():
    points = demo_sweep((4, 8))
    root = ET.fromstring(render_svg(points, title="Trade-off < 8 & beyond"))
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert root.find("s:title", ns).text == "Trade-off < 8 & beyond"
    assert len(root.findall(".//s:circle", ns)) == 4


def test_quantize_cli(capsys):
    assert main(["quantize", "--bits", "4", "--frac", "2", "[-1.125,0.125,3]"]) == 0
    assert json.loads(capsys.readouterr().out) == {"codes": [-5, 1, 7], "values": [-1.25, 0.25, 1.75]}


def test_sweep_cli_with_user_data(tmp_path, capsys):
    source, svg = tmp_path / "linear.npz", tmp_path / "plot.svg"
    np.savez(source, inputs=[[0.25, 0.625]], weight=[[0.5, 0.125]], bias=[0])
    assert main(["sweep", "--widths", "4,8", "--linear-npz", str(source), "--svg", str(svg)]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5
    assert ET.parse(svg).getroot().tag.endswith("svg")


def test_invalid_cli_width(capsys):
    with pytest.raises(SystemExit) as error:
        main(["sweep", "--widths", "1"])
    assert error.value.code == 2
    assert "widths must be in [2, 32]" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_cpp_parity():
    assert run_cpp_parity() == 4064
