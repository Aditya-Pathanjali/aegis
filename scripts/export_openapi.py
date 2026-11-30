"""Writes the API's OpenAPI schema to web/openapi.json (the web app's types are generated from it).

    uv run python scripts/export_openapi.py && (cd web && npm run gen:api)
"""

from __future__ import annotations

import json
from pathlib import Path

from aegis.api.main import app

out = Path(__file__).resolve().parents[1] / "web" / "openapi.json"
out.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Wrote {out}")
