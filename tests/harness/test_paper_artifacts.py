"""paper_artifacts: every figure function runs on the committed tables and produces a caption starting 'Fig <n>.' (skipped where matplotlib or the tables are absent)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "paper_artifacts" / "tables"


@pytest.mark.skipif(not TABLES.exists(), reason="paper_artifacts live on the branch paper-artifacts")
def test_all_figures_draw_from_the_committed_tables(tmp_path):
    pytest.importorskip("matplotlib")
    import os
    env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts"), "MPLBACKEND": "Agg"}
    rc = subprocess.run([sys.executable, "scripts/make_figures.py", "--out", str(tmp_path)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr[-1500:]
    pngs = sorted((tmp_path / "png").glob("*.png"))
    assert len(pngs) == 16 and all(p.stat().st_size > 5000 for p in pngs)
    caps = (tmp_path / "CAPTIONS.md").read_text()
    assert caps.count("### ") == 16 and "Fig 8. THE LADDER" in caps


@pytest.mark.skipif(not TABLES.exists(), reason="paper_artifacts live on the branch paper-artifacts")
def test_tables_have_the_columns_the_figures_need():
    import pandas as pd
    need = {"T01_atlas.csv": {"model", "task", "layer", "dictionary", "capture", "capture_sd", "gap_feat_A_errB_nldr"},
            "T03_ladder_cells.csv": {"d_lin", "d_rlin", "d_linxh", "d_clin", "verdict", "exp"},
            "T16_along_U_by_row_group_gemma3.csv": {"group", "gamma_U", "cos_U", "capture"},
            "T17_ce_per_capture_gemma3_addons.csv": {"addon", "dcapture", "d_ce"}}
    for f, cols in need.items():
        assert cols <= set(pd.read_csv(TABLES / f).columns), f
