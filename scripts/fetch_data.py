#!/usr/bin/env python3
"""
Fetch, pin, parse, and verify public primary crude oil & refined-product
spot and NYMEX WTI futures term-structure datasets from EIA and FRED.

Primary sources (100% public, zero API keys):
  - EIA NYMEX WTI Light Sweet Crude Oil Futures Contracts 1..4 (daily, $/bbl):
      RCLC1d.xls, RCLC2d.xls, RCLC3d.xls, RCLC4d.xls
  - FRED daily spot benchmarks (sourced from U.S. EIA):
      DCOILWTICO.csv    (WTI Cushing Spot, $/bbl)
      DCOILBRENTEU.csv  (Europe Brent Spot, $/bbl)
      DHOILNYH.csv      (NY Harbor No. 2 Heating Oil, $/gal)
      DJFUELUSGULF.csv  (U.S. Gulf Coast Kerosene-Type Jet Fuel, $/gal)
      DGASUSGULF.csv    (U.S. Gulf Coast Conventional Gasoline, $/gal)

CLI modes (strictly mutually exclusive):
  --download  Download missing raw files and write data/manifest.json
  --refresh   Re-download all raw files and regenerate data/manifest.json
  --verify    Strictly read-only fail-closed check against data/manifest.json
              (rejects missing files, extra files, byte-length or SHA-256 mismatch)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

SOURCES: list[dict[str, str]] = [
    {
        "filename": "RCLC1d.xls",
        "series_id": "RCLC1",
        "provider": "U.S. Energy Information Administration (EIA)",
        "description": "Cushing, OK Crude Oil Future Contract 1 (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "eia_xls",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RCLC1d.xls",
    },
    {
        "filename": "RCLC2d.xls",
        "series_id": "RCLC2",
        "provider": "U.S. Energy Information Administration (EIA)",
        "description": "Cushing, OK Crude Oil Future Contract 2 (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "eia_xls",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RCLC2d.xls",
    },
    {
        "filename": "RCLC3d.xls",
        "series_id": "RCLC3",
        "provider": "U.S. Energy Information Administration (EIA)",
        "description": "Cushing, OK Crude Oil Future Contract 3 (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "eia_xls",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RCLC3d.xls",
    },
    {
        "filename": "RCLC4d.xls",
        "series_id": "RCLC4",
        "provider": "U.S. Energy Information Administration (EIA)",
        "description": "Cushing, OK Crude Oil Future Contract 4 (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "eia_xls",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RCLC4d.xls",
    },
    {
        "filename": "DCOILWTICO.csv",
        "series_id": "DCOILWTICO",
        "provider": "FRED / U.S. EIA",
        "description": "Crude Oil Prices: West Texas Intermediate (WTI) - Cushing, Oklahoma (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "fred_csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO",
    },
    {
        "filename": "DCOILBRENTEU.csv",
        "series_id": "DCOILBRENTEU",
        "provider": "FRED / U.S. EIA",
        "description": "Crude Oil Prices: Brent - Europe (Daily, $/bbl)",
        "units": "USD/bbl",
        "format": "fred_csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU",
    },
    {
        "filename": "DHOILNYH.csv",
        "series_id": "DHOILNYH",
        "provider": "FRED / U.S. EIA",
        "description": "No. 2 Heating Oil Prices: New York Harbor (Daily, $/gal)",
        "units": "USD/gal",
        "format": "fred_csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHOILNYH",
    },
    {
        "filename": "DJFUELUSGULF.csv",
        "series_id": "DJFUELUSGULF",
        "provider": "FRED / U.S. EIA",
        "description": "Kerosene-Type Jet Fuel Prices: U.S. Gulf Coast (Daily, $/gal)",
        "units": "USD/gal",
        "format": "fred_csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DJFUELUSGULF",
    },
    {
        "filename": "DGASUSGULF.csv",
        "series_id": "DGASUSGULF",
        "provider": "FRED / U.S. EIA",
        "description": "Conventional Gasoline Prices: U.S. Gulf Coast (Daily, $/gal)",
        "units": "USD/gal",
        "format": "fred_csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGASUSGULF",
    },
]

EXPECTED_FILENAMES = {s["filename"] for s in SOURCES}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python stdlib OLE2 / BIFF8 parser for EIA historical .xls workbooks
# ---------------------------------------------------------------------------

def _extract_ole2_stream(raw: bytes, target_names: tuple[str, ...]) -> bytes:
    """Extract the Workbook/Book stream from an OLE2 Compound Document."""
    if len(raw) < 512 or raw[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("Not a valid OLE2 Compound File")

    sector_shift = struct.unpack_from("<H", raw, 30)[0]
    mini_sector_shift = struct.unpack_from("<H", raw, 32)[0]
    sector_size = 1 << sector_shift
    mini_sector_size = 1 << mini_sector_shift

    num_fat_sectors = struct.unpack_from("<I", raw, 44)[0]
    first_dir_sector = struct.unpack_from("<I", raw, 48)[0]
    mini_cutoff = struct.unpack_from("<I", raw, 56)[0]
    first_minifat_sector = struct.unpack_from("<I", raw, 60)[0]
    num_minifat_sectors = struct.unpack_from("<I", raw, 64)[0]
    first_difat_sector = struct.unpack_from("<I", raw, 68)[0]
    num_difat_sectors = struct.unpack_from("<I", raw, 72)[0]

    ENDOFCHAIN = 0xFFFFFFFE
    FREESECT = 0xFFFFFFFF

    def read_sector(sec_id: int) -> bytes:
        off = (sec_id + 1) * sector_size
        return raw[off : off + sector_size]

    # Collect FAT sector IDs from header DIFAT (109 entries) + DIFAT chain
    fat_sec_ids: list[int] = []
    for i in range(109):
        sid = struct.unpack_from("<I", raw, 76 + 4 * i)[0]
        if sid not in (FREESECT, ENDOFCHAIN):
            fat_sec_ids.append(sid)

    difat_sec = first_difat_sector
    for _ in range(num_difat_sectors):
        if difat_sec in (FREESECT, ENDOFCHAIN):
            break
        sec = read_sector(difat_sec)
        n_ent = (sector_size // 4) - 1
        for i in range(n_ent):
            sid = struct.unpack_from("<I", sec, 4 * i)[0]
            if sid not in (FREESECT, ENDOFCHAIN):
                fat_sec_ids.append(sid)
        difat_sec = struct.unpack_from("<I", sec, 4 * n_ent)[0]

    fat_sec_ids = fat_sec_ids[:num_fat_sectors]
    fat: list[int] = []
    for sid in fat_sec_ids:
        sec = read_sector(sid)
        fat.extend(struct.unpack(f"<{sector_size // 4}I", sec))

    def read_chain(start_sec: int, size_limit: int | None = None) -> bytes:
        out = bytearray()
        sec = start_sec
        seen = 0
        while sec not in (FREESECT, ENDOFCHAIN) and sec < len(fat):
            out.extend(read_sector(sec))
            sec = fat[sec]
            seen += 1
            if seen > len(fat) + 1:
                raise ValueError("Corrupt FAT chain loop")
        return bytes(out[:size_limit]) if size_limit is not None else bytes(out)

    dir_bytes = read_chain(first_dir_sector)
    entries = []
    for off in range(0, len(dir_bytes), 128):
        ent = dir_bytes[off : off + 128]
        if len(ent) < 128:
            break
        name_len = struct.unpack_from("<H", ent, 64)[0]
        obj_type = ent[66]
        if obj_type == 0 or name_len < 2:
            continue
        name = ent[: name_len - 2].decode("utf-16le", errors="replace")
        start_sec = struct.unpack_from("<I", ent, 116)[0]
        stream_size = struct.unpack_from("<I", ent, 120)[0]
        entries.append((name, obj_type, start_sec, stream_size))

    root_entry = next((e for e in entries if e[1] == 5), None)
    mini_stream = b""
    minifat: list[int] = []
    if root_entry and root_entry[2] not in (FREESECT, ENDOFCHAIN):
        mini_stream = read_chain(root_entry[2], root_entry[3])
    if num_minifat_sectors > 0 and first_minifat_sector not in (FREESECT, ENDOFCHAIN):
        mf_bytes = read_chain(first_minifat_sector)
        minifat = list(struct.unpack(f"<{len(mf_bytes) // 4}I", mf_bytes))

    for name, obj_type, start_sec, stream_size in entries:
        if obj_type == 2 and name in target_names:
            if stream_size < mini_cutoff and mini_stream:
                out = bytearray()
                sec = start_sec
                while sec not in (FREESECT, ENDOFCHAIN) and sec < len(minifat):
                    moff = sec * mini_sector_size
                    out.extend(mini_stream[moff : moff + mini_sector_size])
                    sec = minifat[sec]
                return bytes(out[:stream_size])
            return read_chain(start_sec, stream_size)

    raise ValueError(f"Workbook stream not found in OLE2 container (checked {target_names})")


def _decode_rk(rk: int) -> float:
    is_div100 = bool(rk & 0x01)
    is_int = bool(rk & 0x02)
    if is_int:
        val = float(struct.unpack("<i", struct.pack("<I", rk))[0] >> 2)
    else:
        hi = rk & 0xFFFFFFFC
        val = struct.unpack("<d", struct.pack("<II", 0, hi))[0]
    return val / 100.0 if is_div100 else val


def _excel_serial_to_date(serial: float) -> dt.date:
    """Convert Excel 1900-system serial date to Python date."""
    days = int(round(serial))
    # Excel 1900 leap-year bug: serial 60 is non-existent 1900-02-29
    base = dt.date(1899, 12, 30)
    return base + dt.timedelta(days=days)


def parse_eia_xls(path: Path) -> dict[str, float]:
    """Parse EIA daily historical .xls (sheet 'Data 1') -> {YYYY-MM-DD: float}."""
    raw = path.read_bytes()
    wb = _extract_ole2_stream(raw, ("Workbook", "Book"))

    # Scan BOUNDSHEET records (0x0085) to locate 'Data 1' offset
    pos = 0
    n = len(wb)
    sheets: list[tuple[str, int]] = []
    while pos + 4 <= n:
        rec_id, rec_len = struct.unpack_from("<HH", wb, pos)
        data = wb[pos + 4 : pos + 4 + rec_len]
        pos += 4 + rec_len
        if rec_id == 0x0085 and len(data) >= 8:
            bof_off = struct.unpack_from("<I", data, 0)[0]
            cch = data[6]
            flags = data[7]
            if flags & 0x01:
                sname = data[8 : 8 + 2 * cch].decode("utf-16le", errors="replace")
            else:
                sname = data[8 : 8 + cch].decode("latin1", errors="replace")
            sheets.append((sname, bof_off))
        elif rec_id == 0x000A:  # EOF of workbook globals
            break

    data_sheet_off = None
    for sname, bof_off in sheets:
        if sname.strip().lower().startswith("data"):
            data_sheet_off = bof_off
            break
    if data_sheet_off is None:
        raise ValueError(f"Could not find Data sheet in {path.name}; sheets={sheets}")

    # Parse cells (row -> {col: val}) in the Data sheet
    rows: dict[int, dict[int, float]] = {}
    pos = data_sheet_off
    while pos + 4 <= n:
        rec_id, rec_len = struct.unpack_from("<HH", wb, pos)
        data = wb[pos + 4 : pos + 4 + rec_len]
        pos += 4 + rec_len
        if rec_id == 0x000A:  # EOF
            break
        elif rec_id == 0x0203 and len(data) >= 14:  # NUMBER
            r, c, _xf, val = struct.unpack_from("<HHHd", data, 0)
            if c in (0, 1):
                rows.setdefault(r, {})[c] = val
        elif rec_id == 0x027E and len(data) >= 10:  # RK
            r, c, _xf, rk = struct.unpack_from("<HHHI", data, 0)
            if c in (0, 1):
                rows.setdefault(r, {})[c] = _decode_rk(rk)
        elif rec_id == 0x00BD and len(data) >= 6:  # MULRK
            r, c_first = struct.unpack_from("<HH", data, 0)
            c_last = struct.unpack_from("<H", data, len(data) - 2)[0]
            off = 4
            for c in range(c_first, c_last + 1):
                if off + 6 > len(data) - 2:
                    break
                _xf, rk = struct.unpack_from("<HI", data, off)
                off += 6
                if c in (0, 1):
                    rows.setdefault(r, {})[c] = _decode_rk(rk)

    out: dict[str, float] = {}
    for r_idx in sorted(rows):
        rc = rows[r_idx]
        if 0 in rc and 1 in rc:
            serial = rc[0]
            price = rc[1]
            # Valid Excel date serials for 1980..2035 are ~29221..49500
            if 29000.0 <= serial <= 55000.0:
                d_str = _excel_serial_to_date(serial).isoformat()
                out[d_str] = float(price)
    return out


def parse_fred_csv(path: Path) -> dict[str, float]:
    """Parse FRED CSV (observation_date,VALUE) -> {YYYY-MM-DD: float}."""
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Malformed FRED CSV header in {path.name}")
        for row in reader:
            if len(row) < 2:
                continue
            d_str = row[0].strip()
            v_str = row[1].strip()
            if not v_str or v_str == ".":
                continue
            out[d_str] = float(v_str)
    return out


def load_series(filename: str) -> dict[str, float]:
    path = RAW_DIR / filename
    if filename.endswith(".xls"):
        return parse_eia_xls(path)
    return parse_fred_csv(path)


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "oilhedge-silicon/1.0 (+https://github.com/deluair/oilhedge-silicon)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if len(data) < 1024:
        raise RuntimeError(f"Unexpectedly small download ({len(data)} bytes) from {url}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def write_manifest(downloaded_files: set[str]) -> None:
    """Write data/manifest.json while preserving retrieved_utc for unchanged cached files."""
    prev_by_name: dict[str, dict] = {}
    if MANIFEST_PATH.is_file():
        try:
            prev_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for item in prev_manifest.get("files", []):
                if isinstance(item, dict) and "filename" in item:
                    prev_by_name[item["filename"]] = item
        except Exception:
            prev_by_name = {}

    entries = []
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for src in SOURCES:
        path = RAW_DIR / src["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing required raw file: {path}")
        series = load_series(src["filename"])
        dates = sorted(series.keys())
        file_sha = sha256_file(path)
        prev = prev_by_name.get(src["filename"])
        if (
            src["filename"] not in downloaded_files
            and prev is not None
            and prev.get("sha256") == file_sha
            and prev.get("retrieved_utc")
        ):
            retrieved_utc = prev["retrieved_utc"]
        else:
            retrieved_utc = now_utc
        entries.append(
            {
                "filename": src["filename"],
                "series_id": src["series_id"],
                "provider": src["provider"],
                "description": src["description"],
                "units": src["units"],
                "format": src["format"],
                "url": src["url"],
                "bytes": path.stat().st_size,
                "sha256": file_sha,
                "n_observations": len(series),
                "first_date": dates[0] if dates else None,
                "last_date": dates[-1] if dates else None,
                "min_value": min(series.values()) if series else None,
                "max_value": max(series.values()) if series else None,
                "retrieved_utc": retrieved_utc,
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": "oilhedge-silicon-energy-commodities",
        "generated_utc": now_utc,
        "expected_file_count": len(entries),
        "files": entries,
    }
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def cmd_download(refresh: bool) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_files: set[str] = set()
    for src in SOURCES:
        dest = RAW_DIR / src["filename"]
        if refresh or not dest.is_file():
            print(f"[fetch] downloading {src['filename']} from {src['url']} ...")
            download_file(src["url"], dest)
            downloaded_files.add(src["filename"])
        else:
            print(f"[fetch] already present (preserving retrieval timestamp): {src['filename']}")
    write_manifest(downloaded_files)
    print(f"[fetch] pinned {len(SOURCES)} files in data/manifest.json")
    return 0


def cmd_verify() -> int:
    """Strictly read-only fail-closed verification of exact raw file set and SHA-256."""
    if not MANIFEST_PATH.is_file():
        print("ERROR: data/manifest.json does not exist", file=sys.stderr)
        return 1
    if not RAW_DIR.is_dir():
        print("ERROR: data/raw directory does not exist", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: cannot parse data/manifest.json: {exc}", file=sys.stderr)
        return 1

    files_list = manifest.get("files")
    if not isinstance(files_list, list) or len(files_list) != len(SOURCES):
        print(
            f"ERROR: manifest file count mismatch (got {len(files_list) if isinstance(files_list, list) else 'invalid'}, expected {len(SOURCES)})",
            file=sys.stderr,
        )
        return 1

    manifest_names = {entry.get("filename") for entry in files_list if isinstance(entry, dict)}
    if manifest_names != EXPECTED_FILENAMES:
        missing = sorted(EXPECTED_FILENAMES - manifest_names)
        extra = sorted(manifest_names - EXPECTED_FILENAMES)
        print(f"ERROR: manifest filename set mismatch: missing={missing} extra={extra}", file=sys.stderr)
        return 1

    # Reject any unexpected or hidden files in data/raw
    all_raw_entries = {p.name for p in RAW_DIR.iterdir()}
    if all_raw_entries != EXPECTED_FILENAMES:
        missing = sorted(EXPECTED_FILENAMES - all_raw_entries)
        extra = sorted(all_raw_entries - EXPECTED_FILENAMES)
        print(f"ERROR: data/raw exact-set mismatch: missing={missing} extra={extra}", file=sys.stderr)
        return 1

    for entry in files_list:
        fname = entry["filename"]
        path = RAW_DIR / fname
        if not path.is_file() or path.is_symlink():
            print(f"ERROR: {fname} is not a regular file", file=sys.stderr)
            return 1
        actual_bytes = path.stat().st_size
        if actual_bytes != entry.get("bytes"):
            print(f"ERROR: byte-size mismatch for {fname}: actual={actual_bytes} expected={entry.get('bytes')}", file=sys.stderr)
            return 1
        actual_sha = sha256_file(path)
        if actual_sha != entry.get("sha256"):
            print(f"ERROR: SHA-256 mismatch for {fname}: actual={actual_sha} expected={entry.get('sha256')}", file=sys.stderr)
            return 1

    print(f"[verify] OK: all {len(files_list)} pinned EIA/FRED files match data/manifest.json exactly (read-only)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify EIA/FRED crude oil & refined-product datasets.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download missing raw files and write manifest")
    group.add_argument("--refresh", action="store_true", help="Re-download all raw files and regenerate manifest")
    group.add_argument("--verify", action="store_true", help="Read-only fail-closed manifest & SHA-256 verification")
    args = parser.parse_args()

    if args.verify:
        return cmd_verify()
    return cmd_download(refresh=args.refresh)


if __name__ == "__main__":
    raise SystemExit(main())
