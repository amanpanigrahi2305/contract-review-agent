"""Download CUAD v1 (The Atticus Project, CC BY 4.0) into data/cuad/.

Sources (both official):
- Zenodo record 4595826, CUAD_v1.zip: contracts (TXT, PDF), lawyer labels, master_clauses.csv
  (normalized answers such as "Delaware" or "12/31/20") and the README with the license.
- github.com/TheAtticusProject/cuad data.zip: the official train/test split
  (train_separate_questions.json, test.json). The official Hugging Face loader
  (theatticusproject/cuad-qa) downloads this same file.

The dataset is not committed to git. Run `make data`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "cuad"

ZENODO_API = "https://zenodo.org/api/records/4595826"
ZENODO_FILE = "CUAD_v1.zip"
SPLIT_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
LICENSE_LINE = "Creative Commons Attribution 4.0 (CC BY 4.0)"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "cuad-downloader/1.0"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:  # noqa: S310
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def _md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - checksum compare with Zenodo, not security
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _zenodo_file_info() -> dict[str, str | int]:
    req = urllib.request.Request(ZENODO_API, headers={"User-Agent": "cuad-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
        record = json.load(resp)
    license_id = record["metadata"].get("license", {}).get("id")
    if license_id != "cc-by-4.0":
        sys.exit(f"unexpected Zenodo license: {license_id!r}")
    for f in record["files"]:
        if f["key"] == ZENODO_FILE:
            return {
                "url": f["links"]["self"],
                "size": f["size"],
                "md5": f["checksum"].removeprefix("md5:"),
                "license": license_id,
            }
    sys.exit(f"{ZENODO_FILE} not found in Zenodo record")


def _safe_extract(zf: zipfile.ZipFile, member: str, dest_root: Path) -> None:
    target = (dest_root / member).resolve()
    if not str(target).startswith(str(dest_root.resolve())):
        raise ValueError(f"unsafe path in zip: {member}")
    zf.extract(member, dest_root)


def main() -> None:
    info = _zenodo_file_info()
    zen = RAW / ZENODO_FILE
    if not zen.exists() or zen.stat().st_size != info["size"]:
        _download(str(info["url"]), zen)
    md5 = _md5(zen)
    if md5 != info["md5"]:
        sys.exit(f"checksum mismatch for {zen.name}: {md5} != {info['md5']}")
    print(f"{zen.name}: md5 ok ({md5})")

    split_zip = RAW / "cuad_split_data.zip"
    if not split_zip.exists():
        _download(SPLIT_URL, split_zip)

    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zen) as zf:
        for m in zf.namelist():
            if m.endswith("/") or "label_group_xlsx" in m:
                continue
            _safe_extract(zf, m, OUT)
    with zipfile.ZipFile(split_zip) as zf:
        for m in ("test.json", "train_separate_questions.json"):
            _safe_extract(zf, m, OUT / "split")

    readme = (OUT / "CUAD_v1" / "CUAD_v1_README.txt").read_text(encoding="utf-8")
    if LICENSE_LINE not in readme:
        sys.exit("license line not found in CUAD_v1_README.txt; stop and check the license")
    print(f"license ok: '{LICENSE_LINE}' found in CUAD_v1_README.txt")

    manifest = {
        "dataset": "CUAD v1 (Contract Understanding Atticus Dataset), The Atticus Project",
        "license": "CC BY 4.0",
        "license_evidence": [
            f"Zenodo record metadata license id: {info['license']}",
            f"CUAD_v1_README.txt contains: '{LICENSE_LINE}'",
        ],
        "sources": {
            "contracts_labels": {"url": str(info["url"]), "md5": md5},
            "official_split": {"url": SPLIT_URL, "sha256": _sha256(split_zip)},
        },
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"done: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
