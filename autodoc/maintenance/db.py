"""Maintenance database (SQLAlchemy): SQLite locally, PostgreSQL in Docker Compose.

All data is FICTIONAL (Cahier des charges §3.3): registration plates, vehicles, interventions and
tickets are invented for the demonstration; no personal data is stored.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine, select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

PLATE_RE = re.compile(r"^[A-Z]{2}-\d{3}-[A-Z]{2}$")


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Vehicle(Base):
    __tablename__ = "vehicles"
    equipment_id: Mapped[str] = mapped_column(String(9), primary_key=True)   # registration plate (fictional)
    brand: Mapped[str] = mapped_column(String(20))
    model: Mapped[str] = mapped_column(String(40))
    year: Mapped[int] = mapped_column(Integer)
    mileage_km: Mapped[int] = mapped_column(Integer)
    access_group: Mapped[str] = mapped_column(String(8))                      # vp | vu
    interventions: Mapped[list["Intervention"]] = relationship(back_populates="vehicle", order_by="Intervention.date.desc()")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="vehicle")


class Intervention(Base):
    __tablename__ = "interventions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    equipment_id: Mapped[str] = mapped_column(ForeignKey("vehicles.equipment_id"))
    date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    mileage_km: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(60))
    notes: Mapped[str] = mapped_column(Text)
    vehicle: Mapped[Vehicle] = relationship(back_populates="interventions")


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (UniqueConstraint("idempotency_key", name="uq_ticket_idempotency"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    equipment_id: Mapped[str] = mapped_column(ForeignKey("vehicles.equipment_id"))
    title: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="open")          # open | in_progress | closed
    created_by: Mapped[str] = mapped_column(String(60))
    approved_by: Mapped[str] = mapped_column(String(60))
    idempotency_key: Mapped[str] = mapped_column(String(80))
    content_sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    vehicle: Mapped[Vehicle] = relationship(back_populates="tickets")


def make_session_factory(url: str) -> sessionmaker[Session]:
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    engine = create_engine(url, **kwargs)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def vehicle_dict(v: Vehicle) -> dict:
    return {"equipment_id": v.equipment_id, "brand": v.brand, "model": v.model, "year": v.year,
            "mileage_km": v.mileage_km}


def intervention_dict(i: Intervention) -> dict:
    return {"date": i.date.date().isoformat(), "mileage_km": i.mileage_km, "kind": i.kind, "notes": i.notes}


def ticket_dict(t: Ticket) -> dict:
    return {"ticket_id": t.id, "equipment_id": t.equipment_id, "title": t.title, "description": t.description,
            "status": t.status, "created_by": t.created_by, "approved_by": t.approved_by,
            "created_at": t.created_at.isoformat(timespec="seconds") if t.created_at else None}


def get_vehicle(session: Session, equipment_id: str) -> Vehicle | None:
    return session.scalar(select(Vehicle).where(Vehicle.equipment_id == equipment_id))
