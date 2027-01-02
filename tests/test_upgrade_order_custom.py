"""Tests for custom building_order and Town Hall cutoff in upgrade.order."""

from farmbot.config import Config
from farmbot.upgradeparts import order


def test_town_hall_skips_everything_below_it():
    seq = ["research", "building", "hero", "town_hall", "walls", "pets", "equipment"]
    enabled = {k: True for k in ("pets", "hero", "research", "equipment", "building", "town_hall")}
    assert order.plan(seq, enabled) == ["research", "building", "hero"]
    before, after = order.around_walls(seq, enabled, walls=True)
    assert before == ["research", "building", "hero"]
    assert after == []


def test_town_hall_disabled_does_not_skip_below():
    seq = ["research", "town_hall", "building", "walls"]
    enabled = {"research": True, "building": True, "town_hall": False}
    assert order.plan(seq, enabled) == ["research", "building"]
    before, after = order.around_walls(seq, enabled, walls=True)
    assert before == ["research", "building"]
    assert after == []


def test_building_order_customizes_category_priority():
    assert order.building_kinds("none", heroes=False, building_order=["army", "resource", "defense"]) == [
        "army", "resource", "defense"
    ]
    assert order.building_kinds("defense", heroes=False, building_order=["army", "resource", "defense"]) == [
        "defense", "army", "resource"
    ]


def test_config_defaults_include_town_hall_and_building_orders():
    cfg = Config()
    assert "town_hall" in cfg.upgrade.order
    assert cfg.upgrade.building_order == ["defense", "resource", "army"]
    assert cfg.builder.upgrade_building_order == ["defense", "resource", "army"]
    cfg.validate()
