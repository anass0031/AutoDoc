"""Create the fictitious demo accounts (Cahier des charges §2) with fresh tokens.

Writes config/users.yaml (token SHA-256 hashes only) and prints the clear
tokens once. Both config/users.yaml and config/demo_tokens.local.txt are
git-ignored.

    python scripts/create_users.py            # refuses to overwrite
    python scripts/create_users.py --force    # regenerate every token
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autodoc.security import hash_token, new_token  # noqa: E402

DEMO_USERS = [
    {"user_id": "meca_vp", "display_name": "Mécanicien véhicules particuliers", "role": "mecanicien", "groups": ["vp"]},
    {"user_id": "meca_vu", "display_name": "Mécanicien véhicules utilitaires", "role": "mecanicien", "groups": ["vu"]},
    {"user_id": "chef", "display_name": "Chef d'atelier", "role": "chef_atelier", "groups": ["vp", "vu"]},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "config" / "users.yaml"))
    ap.add_argument("--telegram", nargs="*", default=[], metavar="USER=TELEGRAM_ID",
                    help="link Telegram accounts, e.g. --telegram chef=123456789 meca_vp=987654321")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists; use --force to regenerate tokens", file=sys.stderr)
        return 1
    links: dict[str, list[int]] = {}
    for item in args.telegram:
        user, _, tg = item.partition("=")
        links.setdefault(user, []).append(int(tg))
    users, lines = [], []
    for u in DEMO_USERS:
        token = new_token()
        users.append({**u, "token_sha256": hash_token(token), "telegram_ids": links.get(u["user_id"], [])})
        lines.append(f"{u['user_id']:8s} {u['role']:13s} groups={','.join(u['groups']):6s} token={token}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"users": users}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tokens_file = out.parent / "demo_tokens.local.txt"
    tokens_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} and {tokens_file}\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
