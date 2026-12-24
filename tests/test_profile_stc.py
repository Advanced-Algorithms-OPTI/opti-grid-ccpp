import pytest

from scripts.profile_stc import PHASES, main, profile_stc


def test_profile_stc_reports_all_three_phases():
    _stats, timings = profile_stc(side=32, tree="dfs", seeds=[0, 1])

    assert "plan" in timings
    plan_cum = timings["plan"][1]
    assert plan_cum > 0.0

    phase_sum = 0.0
    for func_name, _label in PHASES:
        assert func_name in timings
        tottime, cumtime = timings[func_name]
        assert tottime >= 0.0
        assert cumtime >= tottime
        phase_sum += cumtime

    assert phase_sum <= plan_cum + 1e-6


def test_profile_stc_validates_inputs():
    with pytest.raises(ValueError):
        profile_stc(side=1)
    with pytest.raises(ValueError):
        profile_stc(side=8, tree="invalid")
    with pytest.raises(ValueError):
        profile_stc(side=8, seeds=[])
    with pytest.raises(ValueError):
        profile_stc(side=8, density=1.0)


def test_profile_stc_cli_handles_incomplete_profile_and_open_map(capsys: pytest.CaptureFixture[str]):
    main(["--side", "32", "--density", "0.9", "--seeds", "0"])
    dense_out = capsys.readouterr().out
    assert "Incomplete profile. No ranking available." in dense_out
    assert "Phase ranking:" not in dense_out
    assert "largest share" not in dense_out

    main(["--side", "16", "--seeds", "0"])
    open_out = capsys.readouterr().out
    assert "Phase ranking:" in open_out
    for func_name, _label in PHASES:
        assert func_name in open_out
