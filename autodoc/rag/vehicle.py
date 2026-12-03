"""Vehicle resolution (EF-07): restrict retrieval to the vehicle the user chose
or named in the question.

Priority: explicit selection (menu / API field) > vehicle named in the question.
A Dacia/Renault model named in the question but absent from the corpus is
reported, so the assistant abstains instead of answering from another model.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Dacia / Renault model names, used to detect a vehicle that has no manual.
KNOWN_MODELS = (
    "sandero", "stepway", "logan", "duster", "jogger", "dokker", "lodgy", "spring", "bigster", "mcv",
    "clio", "megane", "captur", "kadjar", "arkana", "austral", "scenic", "espace", "twingo", "zoe",
    "kangoo", "trafic", "master", "express", "alaskan", "talisman", "koleos", "rafale", "symbioz",
)
BRANDS = ("dacia", "renault")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _contains(haystack: str, needle: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


@dataclass
class VehicleResolution:
    tags: list[str] = field(default_factory=list)   # restrict retrieval to these tags
    brand: str | None = None                        # restrict to this brand (if no tag)
    unknown_models: list[str] = field(default_factory=list)  # named but not in the corpus
    source: str = "none"                            # selection | question | none

    @property
    def label(self) -> str | None:
        if self.tags:
            return ", ".join(self.tags)
        return self.brand.capitalize() if self.brand else None


def resolve_vehicle(question: str, available_tags: list[str], selected: str | None = None,
                    selected_brand: str | None = None) -> VehicleResolution:
    tags_norm = {normalize(t): t for t in available_tags}
    if selected:
        sel = normalize(selected)
        if sel in tags_norm:
            return VehicleResolution(tags=[tags_norm[sel]], source="selection")
        return VehicleResolution(unknown_models=[selected], source="selection")

    q = normalize(question)
    matched = [t for t in tags_norm if _contains(q, t)]
    # Keep the most specific tags: "sandero 3" makes "sandero" redundant.
    matched = [t for t in matched if not any(o != t and _contains(o, t) for o in matched)]
    unknown = [m for m in KNOWN_MODELS if _contains(q, m) and not any(_contains(t, m) for t in tags_norm)]

    brand = normalize(selected_brand) if selected_brand else next((b for b in BRANDS if _contains(q, b)), None)
    if matched:
        return VehicleResolution(tags=sorted(tags_norm[t] for t in matched), source="question")
    if unknown:
        return VehicleResolution(unknown_models=unknown, brand=brand, source="question")
    return VehicleResolution(brand=brand, source="question" if brand else "none")
