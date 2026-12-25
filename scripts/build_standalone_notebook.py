#!/usr/bin/env python3
"""Build a 1-file self-contained Google Colab G4 notebook (`dist/QuVis_Pharm_Frontier_G4_Standalone.ipynb`).

Packages the verified `quvis-pharm` source tree as a compact gzip+base64 payload inside a
dedicated fallback cell so the user can drag-and-drop a SINGLE `.ipynb` file into Google
Colab and click "Runtime -> Run all" with zero GitHub push or manual zip upload required.
If `GITHUB_REPO_URL` is set in Cell 2, the notebook still clones/syncs from GitHub as normal.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_NB = ROOT / "notebooks" / "QuVis_Pharm_Frontier_G4.ipynb"
OUT_NB = ROOT / "dist" / "QuVis_Pharm_Frontier_G4_Standalone.ipynb"

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "dist", "data", "runs"}


def build_source_tarball_b64() -> tuple[str, list[str], int]:
    buf = io.BytesIO()
    included: list[str] = []
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if p.suffix in (".pyc", ".pyo", ".pt", ".ckpt", ".zip", ".tar.gz") or p.name == ".DS_Store":
                continue
            tf.add(p, arcname=str(rel))
            included.append(str(rel))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), included, len(raw)


def main() -> int:
    b64, included, raw_bytes = build_source_tarball_b64()
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        git_sha = "local"

    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))

    # Update Cell 0 markdown note to indicate standalone turnkey mode
    nb["cells"][0]["source"].append(
        f"\n\n> **Turnkey Standalone Edition (`{git_sha}`):** Bundles the verified `quvis-pharm` package inline ({len(included)} files, {raw_bytes / 1024:.0f} KB compressed). "
        "Upload this single `.ipynb` to Colab (G4 96 GB), add `HF_TOKEN` in Colab Secrets if needed, and click **Runtime → Run all**!"
    )

    # Wrap base64 cleanly at 100 chars/line inside a dedicated fallback unpack block in Cell 3
    wrapped_lines = [b64[i : i + 100] for i in range(0, len(b64), 100)]
    bundle_code_lines = [
        "#@title 2B. Embedded Turnkey `quvis-pharm` Source Bundle (Auto-Unpacks Only When `GITHUB_REPO_URL` Is Blank)\n",
        "import base64, io, tarfile\n",
        "from pathlib import Path\n",
        "\n",
        "_EMBEDDED_QUVIS_PHARM_B64 = (\n",
        *[f"    \"{chunk}\"\n" for chunk in wrapped_lines],
        ")\n",
        "\n",
        "def unpack_embedded_quvis_pharm(dest: Path) -> None:\n",
        "    dest.mkdir(parents=True, exist_ok=True)\n",
        "    raw = base64.b64decode(_EMBEDDED_QUVIS_PHARM_B64)\n",
        "    with tarfile.open(fileobj=io.BytesIO(raw), mode=\"r:gz\") as tf:\n",
        "        try:\n",
        "            tf.extractall(dest, filter=\"data\")\n",
        "        except TypeError:\n",
        "            tf.extractall(dest)\n",
        f"    print(f\"[bundle] Unpacked embedded quvis-pharm ({git_sha}, {len(included)} files) -> {{dest}}\")\n",
    ]
    bundle_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": bundle_code_lines,
    }

    # Replace Cell 3's interactive zip fallback with automatic unpack_embedded_quvis_pharm(REPO_DIR)
    cell3_src = "".join(nb["cells"][3]["source"])
    target_snippet = """    if found is not None:
        REPO_DIR = found
    else:
        # Interactive fallback: upload a quvis-pharm.zip directly in Colab
        try:
            import zipfile
            from google.colab import files  # type: ignore

            print("[repo] No GITHUB_REPO_URL set and /content/quvis-pharm not found — upload quvis-pharm.zip:")
            uploaded = files.upload()
            zip_name = next((k for k in uploaded if k.endswith(".zip")), None)
            if zip_name is None:
                raise FileNotFoundError("Please upload a .zip archive of quvis-pharm or set GITHUB_REPO_URL in Cell 2.")
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_name, "r") as zf:
                zf.extractall("/content")
            if not (REPO_DIR / "quvis_pharm" / "model.py").exists():
                # Handle zip extracted directly without top-level folder
                with zipfile.ZipFile(zip_name, "r") as zf:
                    zf.extractall(str(REPO_DIR))
        except ImportError as exc:
            raise FileNotFoundError(
                "Set GITHUB_REPO_URL in Cell 2 or upload/copy quvis-pharm to /content/quvis-pharm or Google Drive."
            ) from exc"""
    replacement_snippet = """    if found is not None:
        REPO_DIR = found
    else:
        unpack_embedded_quvis_pharm(REPO_DIR)"""
    assert target_snippet in cell3_src, "Expected fallback block not found in Cell 3"
    cell3_new = cell3_src.replace(target_snippet, replacement_snippet, 1)
    nb["cells"][3]["source"] = [line + "\n" for line in cell3_new.splitlines()]

    # Insert bundle cell right before Cell 3 (after Cell 2)
    nb["cells"].insert(3, bundle_cell)

    # Validate Python AST of every single code cell before writing
    for idx, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c["source"]), filename=f"standalone_cell_{idx}.py")

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(included)} bundled files, commit={git_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
