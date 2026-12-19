"""Dagens värld: kablar med driftstart inom perioden och DK:s hela värmekraft."""
import pandas as pd
import pypsa
import pytest

from nordpsa import inputs, settings, world
from nordpsa.inputs import load_config
from nordpsa.network.market import add_market_connections


def _cfg(sets=()):
    s = settings.resolve("dispatch", "today", [], list(sets), capacities="config")
    cfg = load_config()
    world.prepare_config(cfg, s)
    return cfg


def test_in_service_dates_are_on_in_todays_world():
    # worlds/today.yaml slår på dem sedan 2026-12-19 (run793); defaults.yaml har dem av (2040: hela perioden)
    assert _cfg()["market_in_service"] == {"DK GB": "2023-12-29 15:00"}
    assert _cfg(["market.in_service_dates=false"])["market_in_service"] == {}


@pytest.mark.parametrize("elasticity", [False, True])
def test_cable_is_out_of_service_before_its_start(elasticity):
    cfg = load_config()
    cfg["market_connections"] = [["DK GB", "DK", 1456, "GB"]]
    cfg.setdefault("market_elasticity", {})["enabled"] = elasticity
    cfg["market_in_service"] = {"DK GB": "2023-12-29 15:00"}
    snaps = pd.date_range("2023-12-29 13:00", periods=4, freq="h")
    n = pypsa.Network()
    n.set_snapshots(snaps)
    n.add("Bus", "DK", carrier="AC")
    add_market_connections(n, cfg, {"GB": pd.Series(80.0, index=snaps)})
    gens = [g for g in n.generators.index if g.startswith("DK GB")]
    assert gens
    for g in gens:
        hi, lo = n.generators_t.p_max_pu[g], n.generators_t.p_min_pu[g]
        assert (hi.iloc[:2] == 0).all() and (lo.iloc[:2] == 0).all()
        assert hi.iloc[2:].max() == n.generators.at[g, "p_max_pu"]
        assert lo.iloc[2:].min() == n.generators.at[g, "p_min_pu"]


def test_dk_thermal_all_replaces_only_dk():
    if not (inputs.PROC_DIR / "thermal_dk_all.parquet").exists():
        pytest.skip("data/processed/thermal_dk_all.parquet saknas")
    base = inputs.load_inputs()["thermal_profile"]
    full = inputs.load_inputs(dk_thermal_all=True)["thermal_profile"]
    assert full["DK"].sum() > 2 * base["DK"].sum()
    pd.testing.assert_frame_equal(full.drop(columns="DK"), base.drop(columns="DK"))
