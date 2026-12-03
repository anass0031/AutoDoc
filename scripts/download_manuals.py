"""Download the manuals listed in config/manuals.yaml from their official URLs.

    python scripts/download_manuals.py [--force]

Files are written to data/manuals/ and validated (PDF signature). Existing
files are kept unless --force is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "config" / "manuals.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "manuals"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manuals = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))["manuals"]
    rc = 0
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(300.0, connect=20.0),
                      headers={"User-Agent": "Mozilla/5.0 (AutoDoc academic project)"}) as client:
        for m in manuals:
            target = out / m["file"]
            if target.exists() and target.read_bytes()[:4] == b"%PDF" and not args.force:
                print(f"[skip] {target.name} already present")
                continue
            url = m.get("source_url")
            if not url:
                print(f"[fail] {m['file']}: no source_url")
                rc = 1
                continue
            try:
                r = client.get(url)
                r.raise_for_status()
                if r.content[:4] != b"%PDF":
                    raise ValueError("response is not a PDF (the site may block automated downloads)")
                target.write_bytes(r.content)
                print(f"[ok]   {target.name} ({len(r.content) / 1e6:.1f} MB)")
            except Exception as exc:
                print(f"[fail] {m['file']}: {exc}")
                rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
