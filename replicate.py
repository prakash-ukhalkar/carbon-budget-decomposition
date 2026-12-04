"""
One-command replication of every table and figure in
"Carbon pricing and the Kaya channels: a causal decomposition with negative controls".

    python replicate.py              # full run from the archived raw data (~20-30 min on a laptop)
    python replicate.py --fetch      # additionally re-download the WDI series from the World Bank API
                                     #   (live data may have been revised; archived snapshot is the default)
    python replicate.py --quick      # smoke test: B=99 bootstrap draws, 49 permutations (~5 min)

Steps
  0. verify raw-data checksums against data/raw/data_manifest_v2.json
  1. build the analysis panel            src/v2_panel.py        -> data/processed/v2_panel.csv
  2. validation tests                    tests/test_v2_did.py   (estimator == csdid; exact additivity)
  3. all estimates                       scripts/v2_run_analysis.py, v2_supplement.py -> outputs/v2/tables/
  4. all figures                         scripts/v2_make_figures.py -> outputs/v2/figures/
  5. write outputs/v2/output_manifest.json (sha256 of every table and figure)
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

RAW_FILES = [
    "data/raw/owid/owid-co2-data.csv",
    "data/raw/owid/owid-energy-data.csv",
    "data/raw/world_bank/wdi_long.csv",
    "data/raw/world_bank/wgidataset_with_sourcedata-2025.xlsx",
    "data/raw/wdi/wdi_sector_emissions.csv",
]
WCPD_DIR = "data/raw/carbon_pricing/_dataset/data/CO2/national"
MANIFEST = ROOT / "data" / "raw" / "data_manifest_v2.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_hashes() -> dict:
    out = {p: sha256(ROOT / p) for p in RAW_FILES}
    wcpd = sorted((ROOT / WCPD_DIR).glob("*.csv"))
    h = hashlib.sha256()
    for f in wcpd:
        h.update(f.name.encode())
        h.update(sha256(f).encode())
    out[WCPD_DIR + "/*.csv"] = f"{len(wcpd)} files; combined sha256 {h.hexdigest()}"
    return out


def step(name):
    print(f"\n=== {name} ===", flush=True)
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="re-download WDI series (changes inputs)")
    ap.add_argument("--quick", action="store_true", help="smoke test with few bootstrap/permutation draws")
    ap.add_argument("--write-manifest", action="store_true", help="(maintainer) record raw-data checksums")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    t_all = time.time()

    t = step("0. raw data")
    if a.fetch:
        from src import fetch_wdi_long
        fetch_wdi_long.fetch_all()
    current = raw_hashes()
    if a.write_manifest or not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(current, indent=2))
        print(f"wrote {MANIFEST.name}")
    else:
        ref = json.loads(MANIFEST.read_text())
        bad = [k for k in ref if ref[k] != current.get(k)]
        if bad:
            print("WARNING: raw inputs differ from the archived snapshot:", *bad, sep="\n  ")
            print("Results may differ from the archived outputs. (Expected after --fetch.)")
        else:
            print("all raw-data checksums match the archived snapshot")
    print(f"({time.time() - t:.0f}s)")

    t = step("1. build panel")
    from src.v2_panel import build_panel
    p = build_panel(save=True)
    print(f"{p['iso3'].nunique()} countries, {len(p)} rows ({time.time() - t:.0f}s)")

    if not a.skip_tests:
        t = step("2. validation tests")
        import tests.test_v2_did as tv
        tv.test_matches_csdid()
        print("estimator reproduces csdid (simple & dynamic aggregations)")
        tv.test_kaya_additivity()
        print("channel ATTs sum exactly to the emissions ATT")
        print(f"({time.time() - t:.0f}s)")

    t = step("3. estimation")
    if a.quick:
        os.environ["REPL_QUICK"] = "1"
    runpy.run_path(str(ROOT / "scripts" / "v2_run_analysis.py"), run_name="__main__")
    runpy.run_path(str(ROOT / "scripts" / "v2_supplement.py"), run_name="__main__")
    print(f"({time.time() - t:.0f}s)")

    t = step("4. figures")
    runpy.run_path(str(ROOT / "scripts" / "v2_make_figures.py"), run_name="__main__")
    print(f"({time.time() - t:.0f}s)")

    t = step("5. output manifest")
    outs = sorted((ROOT / "outputs" / "v2").rglob("*"))
    man = {str(f.relative_to(ROOT)).replace("\\", "/"): sha256(f) for f in outs
           if f.is_file() and f.suffix in {".csv", ".png", ".pdf", ".json", ".npz"}
           and f.name != "output_manifest.json"}
    meta = {"python": platform.python_version(), "platform": platform.platform(),
            "quick_mode": a.quick, "runtime_min": round((time.time() - t_all) / 60, 1)}
    (ROOT / "outputs" / "v2" / "output_manifest.json").write_text(json.dumps({"meta": meta, "files": man}, indent=2))
    print(f"{len(man)} output files hashed. Total runtime {meta['runtime_min']} min.")


if __name__ == "__main__":
    main()
