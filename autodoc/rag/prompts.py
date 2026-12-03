"""Versioned prompts (prompts/*.yaml) and source formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.prompts import ChatPromptTemplate

from autodoc.schemas import RetrievedChunk


@dataclass(frozen=True)
class VersionedPrompt:
    version: str
    template: ChatPromptTemplate


@lru_cache(maxsize=8)
def load_prompt(prompts_dir: Path, name: str) -> VersionedPrompt:
    data = yaml.safe_load((prompts_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    tpl = ChatPromptTemplate.from_messages([("system", data["system"]), ("human", data["human"])])
    return VersionedPrompt(version=data.get("version", name), template=tpl)


# Anything resembling our own delimiters is neutralised inside untrusted text.
_TAG_RE = re.compile(r"</?\s*[A-Za-z_][\w\-]*[^<>]{0,200}>")


def sanitize_untrusted(text: str) -> str:
    return _TAG_RE.sub("[balise retirée]", text).replace("{", "(").replace("}", ")")


def format_sources(passages: list[RetrievedChunk]) -> str:
    blocks = []
    for i, r in enumerate(passages, start=1):
        c = r.chunk
        page = f"page {c.page_number}" + (f" (imprimée {c.printed_page})" if c.printed_page else "")
        header = f'<source id="{i}" notice="{c.document_name}" vehicule="{c.vehicle_model}" {page}'
        if c.section:
            header += f' section="{sanitize_untrusted(c.section)}"'
        blocks.append(f"{header}>\n{sanitize_untrusted(c.text)}\n</source>")
    return "\n\n".join(blocks)
