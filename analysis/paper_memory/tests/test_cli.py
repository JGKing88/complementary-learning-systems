from analysis.paper_memory import cli, paths


def test_store_root_follows_pm_root(pm_root):
    assert paths.root() == pm_root
    assert paths.run_dir("T1-x-s42") == pm_root / "runs" / "T1-x-s42"


def test_unbuilt_group_says_which_build_owns_it(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_module", lambda name: None)
    assert cli.main(["status"]) == 2
    assert "build B8" in capsys.readouterr().err


def test_no_group_prints_help():
    assert cli.main([]) == 2
