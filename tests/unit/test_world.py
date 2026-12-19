"""world.prepare_config mot den riktiga zones.yaml: scenarier, NTC och deras ordning."""
import pytest

from nordpsa import settings, world
from nordpsa.inputs import load_config


def _prepare(mode="expansion", world_name="2040_svk_mm", sets=(), experiments=(),
             capacities="optimized"):
    s = settings.resolve(mode, world_name, experiments, list(sets), capacities=capacities)
    cfg = load_config()
    extras = world.prepare_config(cfg, s)
    return cfg, extras


def _link(cfg, z0, z1):
    return next(l[2] for l in cfg["links"] if l[0] == z0 and l[1] == z1)


def _cable(cfg, name):
    return next(m[2] for m in cfg["market_connections"] if m[0] == name)


def test_today_freezes_every_technology_and_keeps_todays_grid():
    base = load_config()
    cfg, extras = _prepare("dispatch", "today", capacities="config")
    assert all(not t.get("extendable", False)
               for t in cfg["costs"].values() if isinstance(t, dict))
    # inget framtida nät; bara snitt 2 och NO-S↔SE-S skiljer (today.yaml: 5400 / 500)
    changed = (["SE-N", "SE-S"], ["NO-S", "SE-S"])
    assert [l for l in cfg["links"] if l[:2] not in changed] == \
           [l for l in base["links"] if l[:2] not in changed]
    assert _link(cfg, "SE-N", "SE-S") == 5400
    assert _link(cfg, "NO-S", "SE-S") == 500
    assert [b[0] for b in extras["batteries"]] == [b[0] for b in base["baseline_batteries"]]
    assert cfg["costs"]["hydro"]["spill_cost_eur_per_mwh"] == 0.1  # dispatch-värdet


def test_2040_grid_applies_expansion_then_scenario_overrides():
    cfg, _ = _prepare()
    assert _link(cfg, "SE-N", "FI") == 2000        # links_expansion_overrides (Aurora)
    assert _link(cfg, "SE-N", "SE-S") == 9000      # demand-scenariots snitt 2
    assert _link(cfg, "NO-N", "NO-S") == 1500      # scenariot vinner över expansionsvärdet
    assert cfg["costs"]["hydro"]["spill_cost_eur_per_mwh"] == 50


def test_cli_ntc_override_wins_over_scenario():
    cfg, _ = _prepare(sets=["grid.ntc_override.SE-N:SE-S=5000"])
    assert _link(cfg, "SE-N", "SE-S") == 5000


def test_market_scale_then_named_override():
    cfg, _ = _prepare(sets=["market.ntc_scale=0.5", "market.ntc_override.FI EE=1234"])
    assert _cable(cfg, "FI EE") == 1234            # namngiven kabel vinner
    assert _cable(cfg, "DK DE") == pytest.approx(4500 * 0.5)   # scenariots värde, halverat


def test_unknown_link_or_cable_is_an_error():
    with pytest.raises(SystemExit, match="ntc_override"):
        _prepare(sets=["grid.ntc_override.SE-N:DK=1"])
    with pytest.raises(SystemExit, match="kontinentkabel"):
        _prepare(sets=["market.ntc_override.XX YY=1"])


def test_no_market_removes_all_cables():
    cfg, _ = _prepare(sets=["market.enabled=false"])
    assert cfg["market_connections"] == []


def test_cost_scenario_adds_interest_during_construction():
    cfg, _ = _prepare()
    base = load_config()
    p = base["cost_scenarios"]["svk_2040"]["nuclear"]
    idc = 1 + p["build_years"] / 2 * base["costs"]["discount_rate"]
    assert cfg["costs"]["nuclear"]["overnight_eur_per_w"] == pytest.approx(p["oc_eur_per_kw"] * idc / 1000)
    # fom_fraction räknas mot OC inkl. byggränta så att absolut O&M bevaras
    assert cfg["costs"]["nuclear"]["fom_fraction"] * p["oc_eur_per_kw"] * idc == pytest.approx(p["fom_eur_per_kw"])


def test_cost_scale_scales_overnight_before_interest_and_keeps_fom():
    base, _ = _prepare()
    cfg, _ = _prepare(sets=["scenario.cost_scale={nuclear: 1.5}"])
    oc = lambda c: c["costs"]["nuclear"]["overnight_eur_per_w"]
    assert oc(cfg) == pytest.approx(1.5 * oc(base))
    # absolut fast D&U (€/kW/år) oförändrad
    fom = lambda c: c["costs"]["nuclear"]["fom_fraction"] * oc(c)
    assert fom(cfg) == pytest.approx(fom(base))
    assert cfg["costs"]["wind_offshore"]["overnight_eur_per_w"] == pytest.approx(
        base["costs"]["wind_offshore"]["overnight_eur_per_w"])


def test_build_years_changes_interest_during_construction():
    base, _ = _prepare()
    cfg, _ = _prepare(sets=["scenario.build_years={nuclear: 10}"])
    r = base["costs"]["discount_rate"]
    p = base["cost_scenarios"]["svk_2040"]["nuclear"]
    oc = lambda c: c["costs"]["nuclear"]["overnight_eur_per_w"]
    assert oc(cfg) / oc(base) == pytest.approx((1 + 10 / 2 * r) / (1 + p["build_years"] / 2 * r))
    assert cfg["costs"]["nuclear"]["build_years"] == 10


def test_zone_rate_also_sets_interest_during_construction():
    from nordpsa.network.costs import overnight_at_rate
    cfg, _ = _prepare()
    t = cfg["costs"]["nuclear"]
    r = cfg["costs"]["discount_rate"]
    oc4, fom4 = overnight_at_rate(t, r, 0.04, 0.02)
    oc0 = t["overnight_eur_per_w"] / (1 + t["build_years"] / 2 * r)
    assert oc4 == pytest.approx(oc0 * (1 + t["build_years"] / 2 * 0.04))
    assert fom4 * oc4 == pytest.approx(t["fom_fraction"] * t["overnight_eur_per_w"])   # absolut D&U bevarad
    assert overnight_at_rate(t, r, r, 0.02) == (t["overnight_eur_per_w"], t["fom_fraction"])


def test_vom_replaces_scenario_variable_cost_only_for_named_tech():
    base, _ = _prepare()
    cfg, _ = _prepare(sets=["scenario.vom={nuclear: 12}"])
    assert cfg["costs"]["nuclear"]["vom_eur_per_mwh"] == 12.0
    assert cfg["costs"]["nuclear"]["overnight_eur_per_w"] == pytest.approx(base["costs"]["nuclear"]["overnight_eur_per_w"])
    assert cfg["costs"]["gas"]["vom_eur_per_mwh"] == base["costs"]["gas"]["vom_eur_per_mwh"]
    with pytest.raises(SystemExit):
        _prepare(sets=["scenario.vom={nuklear: 12}"])


def test_cost_scale_rejects_unknown_tech():
    with pytest.raises(SystemExit):
        _prepare(sets=["scenario.cost_scale={nuklear: 1.5}"])


def test_battery_total_rescales_scenario_batteries():
    _, extras = _prepare(sets=["scenario.battery_total=[25, 4]"])
    assert sum(p for _, p, _ in extras["batteries"]) == pytest.approx(25_000)
    assert {h for _, _, h in extras["batteries"]} == {4.0}


def test_battery_keep_scenario_keeps_free_batteries_beside_investable():
    _, free = _prepare()
    _, gone = _prepare(sets=["battery.endogenous=true"])
    _, kept = _prepare(sets=["battery.endogenous=true", "battery.keep_scenario=true"])
    assert free["batteries"] and gone["batteries"] == []
    assert kept["batteries"] == free["batteries"]
    assert kept["battery_invest"] is not None and kept["battery_invest"]["extendable"]


def test_heat_tax_zero():
    cfg, _ = _prepare(experiments=["notax"])
    assert cfg["heat"]["enabled"] and cfg["heat"]["el_tax_eur_per_mwh"] == 0.0


def test_discount_rates_by_zone():
    cfg, _ = _prepare(experiments=["se_disc3"])
    assert cfg["costs"]["nuclear"]["discount_rate_by_zone"] == {"SE-N": 0.03, "SE-S": 0.03}
    assert cfg["costs"]["wind_offshore"]["discount_rate_by_zone"] == {"SE-N": 0.03, "SE-S": 0.03}


def test_extra_load_and_soc_anchor_override():
    cfg, _ = _prepare(sets=["scenario.extra_load_mw.SE-S=1000", "hydro.soc_initial.FI=0.4"])
    assert cfg["additional_load_mw"]["SE-S"] >= 1000
    assert cfg["zones"]["FI"]["hydro_soc_initial"] == 0.4


def test_price_scale_multiplies_cable_prices_after_scenario_level():
    import pandas as pd
    idx = pd.date_range("2024-01-01", periods=4, freq="h")
    base = {"DE-LU": pd.Series([50.0, 70, 90, 110], idx), "SE-S": pd.Series(40.0, idx)}
    for k, expect in [(None, 1.0), (1.1, 1.1), (0.9, 0.9)]:
        sets = [] if k is None else [f"market.price_scale={k}"]
        s = settings.resolve("expansion", "2040_svk_mm", [], sets)
        cfg = load_config()
        world.prepare_config(cfg, s)
        mp = {b: v.copy() for b, v in base.items()}
        world.scale_continent_prices(cfg, s, mp)
        target = cfg["demand_scenarios"][s["scenario"]["demand"]]["continent_price_eur_mwh"]["DE-LU"]
        assert mp["DE-LU"].mean() == pytest.approx(target * expect)          # scenariots nivå × skala
        assert (mp["DE-LU"] / mp["DE-LU"].mean()).tolist() == pytest.approx(  # timformen bevaras
            (base["DE-LU"] / base["DE-LU"].mean()).tolist())
        assert mp["SE-S"].mean() == pytest.approx(40.0)                       # nordiska serier orörda


def test_offwind_fixed_mw_reaches_cost_config():
    cfg, _ = _prepare(sets=["vre.offwind_fixed_mw={DK: 3000, SE-N: 1000}"])
    assert cfg["costs"]["wind_offshore"]["fixed_mw"] == {"DK": 3000.0, "SE-N": 1000.0}
    with pytest.raises(SystemExit):
        _prepare(sets=["vre.offwind_fixed_mw={XX: 1000}"])
