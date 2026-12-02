"""B5: the one scorer, against values computed by hand on a 3-block record.

The record (fixtures_b4b5.REACHED), 4 block-end episodes per arena:

    a[0, 0] = 3/4
    a[1, 0] = 2/4   a[1, 1] = 4/4
    a[2, 0] = 1/4   a[2, 1] = 2/4   a[2, 2] = 3/4

    P          = (3/4 + 4/4 + 3/4) / 3 = 5/6
    ACC        = (1/4 + 2/4 + 3/4) / 3 = 1/2
    forgetting = 5/6 - 1/2 = 1/3
    by arrival = [1/4, 2/4, 3/4]
    against N  = N=1: 3/4;  N=2: (2/4 + 4/4)/2 = 3/4;  N=3: 1/2

SPL: optimal length 2 everywhere; path length 2 on block 0 (ratio 1), 4
elsewhere (ratio 1/2), except block 2 arena 2 episode 0 at path 1 (ratio
min(1, 2/max(1, 2)) = 1). Reached episodes contribute their ratio:
    block 0:  3 x 1                      = 3
    block 1:  2 x 1/2 + 4 x 1/2          = 3
    block 2:  1 x 1/2 + 2 x 1/2 + (1 + 1/2 + 1/2) = 3.5
    SPL = 9.5 / 24 (6 arena-blocks x 4 episodes)
"""
from __future__ import annotations

import json
import os
import stat

import numpy as np
import pytest

from analysis.paper_memory import cli, paths, score, store
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    complete_protocol_run, repo_contract, synthetic_blockend,
)

pytestmark = pytest.mark.usefixtures("repo_contract")
EXACT = dict(rel=0, abs=1e-12)


@pytest.fixture(autouse=True)
def _writable_tmp():
    yield
    for dirpath, _dirs, _files in os.walk(paths.root()):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


def test_scores_match_hand_computed_values():
    r = synthetic_blockend()
    s = score.scores(r["reached"], r["path_len"], r["optimal_len"])
    assert s["P"] == pytest.approx(5 / 6, **EXACT)
    assert s["ACC"] == pytest.approx(1 / 2, **EXACT)
    assert s["forgetting"] == pytest.approx(1 / 3, **EXACT)
    assert s["SPL"] == pytest.approx(9.5 / 24, **EXACT)
    assert s["success_by_arrival"] == pytest.approx([1 / 4, 2 / 4, 3 / 4], **EXACT)
    assert s["success_vs_n"] == pytest.approx([3 / 4, 3 / 4, 1 / 2], **EXACT)
    assert s["a"] == [[0.75, None, None], [0.5, 1.0, None], [0.25, 0.5, 0.75]]
    assert (s["n_arenas"], s["episodes"]) == (3, 4)


def test_entries_before_arrival_never_count():
    r = synthetic_blockend()
    r["reached"][0, 2] = True                # garbage above the diagonal
    r["path_len"][0, 2] = np.nan
    s = score.scores(r["reached"], r["path_len"], r["optimal_len"])
    assert s["P"] == pytest.approx(5 / 6, **EXACT)
    assert s["SPL"] == pytest.approx(9.5 / 24, **EXACT)


def test_a_start_inside_the_goal_counts_one():
    reached = np.ones((1, 1, 2), bool)
    zero = np.zeros((1, 1, 2), np.float32)
    assert score.scores(reached, zero, zero)["SPL"] == 1.0


def test_pm_score_writes_the_summary_into_a_read_only_run(capsys):
    rid = complete_protocol_run()
    assert cli.main(["score", rid]) == 0
    s = json.loads((store.run_path(rid) / store.SUMMARY).read_text())
    assert s["P"] == pytest.approx(5 / 6, **EXACT)
    assert s["blockend_sha256"] == store.file_sha256(store.run_path(rid) / store.BLOCKEND)
    assert s["scorer_version"] == score.SCORER_VERSION
    assert store.writable_paths(store.run_path(rid)) == []
    assert score.summary_problems(rid) == []
    assert cli.main(["score", "--all"]) == 0           # safe to run twice
    assert "1 scored, 0 failed" in capsys.readouterr().out


def test_only_complete_protocol_runs_are_scored():
    store.plan_run("T2-iw-ewc-noxi-s42@final--3x2--p5", "protocol",
                   {"config": {"blockend_episodes": 4}})
    with pytest.raises(store.StoreError, match="only complete runs"):
        score.score("T2-iw-ewc-noxi-s42@final--3x2--p5")
    store.plan_run("T2-iw-pre-noxi-s42", "training", {"config": {}})
    with pytest.raises(store.StoreError, match="only protocol runs"):
        score.score("T2-iw-pre-noxi-s42")
