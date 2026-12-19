"""grid.link_upgrades: intern länk som förstärktes inom perioden (Aurora SE-N–FI från 2025-11-14)."""
import pandas as pd
import pypsa

from nordpsa import settings, world
from nordpsa.inputs import load_config
from nordpsa.network.core import add_buses, add_links


def _cfg(mode, w, sets=()):
    s = settings.resolve(mode, w, [], list(sets), capacities="config")
    cfg = load_config()
    world.prepare_config(cfg, s)
    return cfg


def test_aurora_is_on_in_todays_world():
    # worlds/today.yaml slår på den sedan 2026-12-19 (run796); defaults.yaml har den av
    assert _cfg("dispatch", "today")["link_upgrades_active"] == [("SE-N", "FI", 1550.0, 2000.0, "2025-11-14 00:00")]
    assert _cfg("dispatch", "today", ["grid.link_upgrades=false"])["link_upgrades_active"] == []


def test_skipped_when_the_world_already_has_the_upgrade():
    # 2040-världen har Aurora (links_expansion_overrides, 2000) hela perioden
    cfg = _cfg("expansion", "2040_svk_mm", ["grid.link_upgrades=true"])
    assert cfg["link_upgrades_active"] == []


def test_capacity_steps_at_the_start_in_both_directions():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-11-13 22:00", periods=4, freq="h"))
    cfg = {"zones": {"SE-N": {}, "FI": {}}, "links": [["SE-N", "FI", 1550]],
           "link_upgrades_active": [("SE-N", "FI", 1550.0, 2000.0, "2025-11-14 00:00")]}
    add_buses(n, cfg)
    add_links(n, cfg)
    assert n.links.at["SE-N-FI", "p_nom"] == 2000
    cap = n.links_t.p_max_pu["SE-N-FI"] * 2000
    assert list(cap.round(6)) == [1550, 1550, 2000, 2000]
    assert (n.links_t.p_min_pu["SE-N-FI"] == -n.links_t.p_max_pu["SE-N-FI"]).all()
