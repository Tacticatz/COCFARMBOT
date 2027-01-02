"""Which kinds of upgrade a round goes for, and in what order."""

from __future__ import annotations

import logging

from farmbot.config import BuilderConfig, UpgradeConfig

log = logging.getLogger("farmbot.tasks.upgrade")  # (its lines keep the name they had in upgrade.py)

BUILDING_KINDS = ("defense", "resource", "army")  # the filter's types, heroes aside
WALLS = "walls"  # the walls' place in an upgrade order: they're upgraded by the village's own task
STOP_AT = "town_hall"  # when enabled in upgrade.order, anything listed below it is skipped


def active_order(order: list[str], enabled: dict[str, bool]) -> list[str]:
    """``order``, cut off right after ``town_hall`` when Town Hall is enabled
    so anything dragged below Town Hall (e.g. walls, defenses) is skipped."""
    if STOP_AT in order and enabled.get(STOP_AT):
        return order[:order.index(STOP_AT)]
    return list(order)


def building_kinds(first: str, heroes: bool, building_order: list[str] | None = None) -> list[str | None]:
    """The kinds of building in the order they get builders; ``None``: any
    kind, the dearest of anything (heroes too, so only while heroes are
    upgraded)."""
    base = [k for k in (building_order or BUILDING_KINDS) if k in BUILDING_KINDS]
    for k in BUILDING_KINDS:
        if k not in base:
            base.append(k)
    if first == "none":
        return [None] if heroes and not building_order else list(base) + ([None] if heroes else [])
    rest = [k for k in base if k != first]
    return [first, *rest] + ([None] if heroes else [])


def plan(order: list[str], enabled: dict[str, bool]) -> list[str]:
    """The kinds of upgrade that are on, in their order (walls and town_hall left out)."""
    active = active_order(order, enabled)
    return [k for k in active if k not in (WALLS, STOP_AT) and enabled.get(k)]


def around_walls(order: list[str], enabled: dict[str, bool], walls: bool) -> tuple[list[str], list[str]]:
    """The kinds of upgrade that are on, split at the walls' place in
    ``order``: those before the walls, and those after (none, with the
    walls off or last or skipped below ``town_hall``). The walls take their
    turn between the two."""
    active = active_order(order, enabled)
    kinds = plan(order, enabled)
    if not walls or WALLS not in active:
        return kinds, []
    place = active.index(WALLS)
    return [k for k in kinds if active.index(k) < place], [k for k in kinds if active.index(k) > place]


def home_kinds(ucfg: UpgradeConfig) -> dict[str, bool]:
    """The home village's kinds of upgrade, each on or off (``upgrade.*``)."""
    return {"pets": ucfg.pets, "hero": ucfg.heroes, "research": ucfg.lab, "equipment": ucfg.equipment,
            "building": ucfg.buildings, "town_hall": ucfg.town_hall}


def builder_kinds(bcfg: BuilderConfig, toward: "bob.Picks | None" = None) -> dict[str, bool]:
    """The builder base's, the same (``builder.upgrade_*``); with B.O.B's
    ``toward`` wanting heroes, heroes are on."""
    return {"hero": bcfg.upgrade_heroes or bool(toward and toward.heroes), "research": bcfg.upgrade_lab,
            "building": bcfg.upgrade_buildings}


def _drop_locked(kinds: list[str], locked: dict[str, str] | None) -> None:
    """Takes the kinds this account hasn't unlocked yet out of ``kinds`` (in place), saying why."""
    for kind, feature in (("pets", "pets"), ("hero", "heroes"), ("research", "research"),
                          ("equipment", "equipment")):
        if kind in kinds and feature in (locked or {}):
            log.info("Upgrades: no %s: %s", "heroes" if kind == "hero" else kind, locked[feature])
            kinds.remove(kind)
