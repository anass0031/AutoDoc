"""Fictional demo data: one vehicle per manual of the corpus (Cahier §3.3: "véhicules, entretiens et
tickets fictifs"). Plates use the French format but are invented.

    python -m autodoc.maintenance.seed [--reset]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete

from autodoc.maintenance.db import Intervention, Ticket, Vehicle, make_session_factory

VEHICLES = [
    # plate, brand, model, year, km, group
    ("AA-101-AD", "Dacia", "Sandero 3", 2023, 41200, "vp"),
    ("AA-102-AD", "Dacia", "Jogger", 2024, 18900, "vp"),
    ("AA-103-AD", "Dacia", "Sandero 2", 2017, 132400, "vp"),
    ("AA-104-AD", "Dacia", "Duster 2", 2022, 67300, "vp"),
    ("AA-105-AD", "Dacia", "Dokker", 2020, 158900, "vu"),
    ("BB-201-RN", "Renault", "Clio 5", 2025, 12100, "vp"),
    ("BB-202-RN", "Renault", "Captur 2", 2025, 23800, "vp"),
    ("BB-203-RN", "Renault", "Megane E-Tech", 2024, 35600, "vp"),
    ("BB-204-RN", "Renault", "Kangoo 3", 2025, 54700, "vu"),
    ("BB-205-RN", "Renault", "Trafic 3", 2024, 98300, "vu"),
]
KINDS = [
    ("Vidange et filtre à huile", "Huile remplacée, filtre à huile neuf, niveau contrôlé."),
    ("Contrôle des freins", "Plaquettes avant à 40 %, disques conformes."),
    ("Pneumatiques", "Permutation avant/arrière, pressions ajustées à froid."),
    ("Batterie", "Test batterie : tension faible au démarrage, recharge effectuée."),
    ("Révision annuelle", "Points de contrôle constructeur effectués, aucun défaut relevé."),
    ("Climatisation", "Recharge du circuit de climatisation."),
]


def seed(url: str, reset: bool = False) -> dict:
    factory = make_session_factory(url)
    with factory() as s:
        if reset:
            s.execute(delete(Ticket))
            s.execute(delete(Intervention))
            s.execute(delete(Vehicle))
            s.commit()
        if s.get(Vehicle, VEHICLES[0][0]) is not None:
            return {"seeded": False}
        base = datetime(2026, 11, 15, 9, 0, tzinfo=timezone.utc)
        for n, (plate, brand, model, year, km, group) in enumerate(VEHICLES):
            s.add(Vehicle(equipment_id=plate, brand=brand, model=model, year=year, mileage_km=km, access_group=group))
            for k in range(3):
                kind, notes = KINDS[(n + k) % len(KINDS)]
                s.add(Intervention(equipment_id=plate, date=base - timedelta(days=120 * (k + 1) + 7 * n),
                                   mileage_km=max(1000, km - 9000 * (k + 1)), kind=kind, notes=notes))
        # two pre-existing open tickets (so get_open_tickets returns something)
        s.add(Ticket(equipment_id="AA-104-AD", title="Bruit au freinage à l'avant",
                     description="Client signale un grincement au freinage. Contrôle des plaquettes à prévoir.",
                     status="open", created_by="meca_vp", approved_by="chef", idempotency_key="seed-1",
                     content_sha256="seed"))
        s.add(Ticket(equipment_id="BB-205-RN", title="Témoin de pression des pneus allumé",
                     description="Témoin orange allumé au tableau de bord, pressions à contrôler.",
                     status="open", created_by="meca_vu", approved_by="chef", idempotency_key="seed-2",
                     content_sha256="seed"))
        s.commit()
    return {"seeded": True, "vehicles": len(VEHICLES)}


def main() -> int:
    from autodoc.config import get_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    print(seed(get_settings().maintenance_db_url, reset=args.reset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
