# PWW-DISCLOSURE: public
"""Parser and EDA for the public container stowage benchmark
(Larsen & Pacino, *Maritime Economics & Logistics*, 2020;
 https://github.com/maritimelab/Stowage-Planning-Benckmark, CC-licensed).

This module (released with paper B) reads the benchmark's vessel profiles and
container loadlists into plain Python dataclasses, with no external dependencies
beyond the standard library. It is the data layer for the RL stowage experiments.

Loadlist format (per instance file):
  # Parameters: nPorts nContainers
  <nPorts> <nContainers>
  # Transport type: id length=(20,40) weight type=(DC,RC,HC,HR)
  <id> <length> <weight> <type> ...          (one per transport type)
  # Container: startPort endPort typeId [bay stack tier slot]
  <POL> <POD> <typeId> [<bay> <stack> <tier> <slot>] ...   (one per container)

Vessel format (essentials):
  # Ship: bays stacks tiers tcgTollerance
  <bays> <stacks> <tiers> <tcgTol>
  ## HydroPoints: displacement minLcg maxLcg metacenter
  <disp> <minLcg> <maxLcg> <metacenter> ...   (hydrostatic table for stability)

Run as a script to print an EDA summary over all 27 instances.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BENCH = Path(__import__("pww_data").resolve("stowage-benchmark"))


@dataclass(frozen=True)
class TransportType:
    id: int
    length: int          # 20 or 40 (ft)
    weight: float        # tons
    kind: str            # DC / RC / HC / HR (dry, reefer, high-cube, high-cube reefer)


@dataclass(frozen=True)
class Container:
    pol: int             # start port (0-based)
    pod: int             # end port
    type_id: int
    placement: Optional[Tuple[int, int, int, int]] = None   # (bay, stack, tier, slot)


@dataclass
class LoadList:
    name: str
    n_ports: int
    n_containers: int
    types: Dict[int, TransportType]
    containers: List[Container]

    def type_of(self, c: Container) -> TransportType:
        return self.types[c.type_id]


@dataclass
class Vessel:
    name: str
    bays: int
    stacks: int
    tiers: int
    tcg_tol: float
    hydro: List[Tuple[float, float, float, float]] = field(default_factory=list)

    @property
    def n_cells(self) -> int:
        return self.bays * self.stacks * self.tiers


def _rows(path: Path):
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            yield s


def parse_loadlist(path: Path) -> LoadList:
    text = path.read_text().splitlines()
    n_ports = n_cont = 0
    types: Dict[int, TransportType] = {}
    containers: List[Container] = []
    section = None
    for line in text:
        s = line.strip()
        if not s:
            continue
        if s.startswith("# Parameters"):
            section = "param"; continue
        if s.startswith("# Transport type"):
            section = "type"; continue
        if s.startswith("# Container"):
            section = "cont"; continue
        if s.startswith("#"):
            section = None; continue
        f = s.split()
        if section == "param":
            n_ports, n_cont = int(f[0]), int(f[1])
        elif section == "type":
            types[int(f[0])] = TransportType(int(f[0]), int(f[1]), float(f[2]), f[3])
        elif section == "cont":
            place = (tuple(int(x) for x in f[3:7]) if len(f) >= 7 else None)
            containers.append(Container(int(f[0]), int(f[1]), int(f[2]), place))
    return LoadList(path.stem, n_ports, n_cont, types, containers)


def parse_vessel(path: Path) -> Vessel:
    lines = path.read_text().splitlines()
    bays = stacks = tiers = 0; tcg = 0.0; hydro = []
    section = None
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("# Ship"):
            section = "ship"; continue
        if s.startswith("## HydroPoints"):
            section = "hydro"; continue
        if s.startswith("#"):
            section = None; continue
        f = s.split()
        if section == "ship":
            bays, stacks, tiers, tcg = int(f[0]), int(f[1]), int(f[2]), float(f[3])
        elif section == "hydro" and len(f) >= 4:
            try:
                hydro.append(tuple(float(x) for x in f[:4]))
            except ValueError:
                section = None
    return Vessel(path.stem, bays, stacks, tiers, tcg, hydro)


def all_vessels() -> Dict[str, Vessel]:
    return {p.stem: parse_vessel(p)
            for p in sorted((BENCH / "vessel_data").glob("vessel_*.txt"))}


def all_loadlists() -> List[LoadList]:
    out = []
    for v in ("Vessel_S", "Vessel_M", "Vessel_L"):
        out += [parse_loadlist(p)
                for p in sorted((BENCH / "container_instances" / v).glob("*.txt"))]
    return out


def _eda():
    print("=== Vessels ===")
    for name, v in all_vessels().items():
        print(f"  {name}: {v.bays} bays × {v.stacks} stacks × {v.tiers} tiers "
              f"= {v.n_cells:,} cells; hydro points={len(v.hydro)}; tcgTol={v.tcg_tol}")
    print("\n=== Container instances (27) ===")
    print(f"  {'instance':<10} {'ports':>5} {'#cont':>6} {'%40ft':>6} {'%reefer':>7} "
          f"{'avgWt':>6} {'placed':>6}")
    lls = all_loadlists()
    for ll in lls:
        n = ll.n_containers
        ft40 = sum(1 for c in ll.containers if ll.type_of(c).length == 40)
        reef = sum(1 for c in ll.containers if ll.type_of(c).kind in ("RC", "HR"))
        wt = sum(ll.type_of(c).weight for c in ll.containers) / max(n, 1)
        placed = sum(1 for c in ll.containers if c.placement is not None)
        print(f"  {ll.name:<10} {ll.n_ports:>5} {n:>6} {100*ft40/n:>5.0f}% "
              f"{100*reef/n:>6.0f}% {wt:>6.1f} {100*placed/n:>5.0f}%")
    tot = sum(ll.n_containers for ll in lls)
    print(f"\n  총 인스턴스 {len(lls)}개, 총 컨테이너 {tot:,}개, "
          f"항구 {lls[0].n_ports} (rotation)")


if __name__ == "__main__":
    if not BENCH.exists():
        print(f"benchmark not found at {BENCH}", file=sys.stderr); sys.exit(1)
    _eda()
