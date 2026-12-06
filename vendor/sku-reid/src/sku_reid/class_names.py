from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def ensure_provenance(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "source_sku_id" not in df.columns:
        df["source_sku_id"] = df["sku_id"].astype(str)
    if "raw_class_name" not in df.columns:
        df["raw_class_name"] = df["source_sku_id"].astype(str).str.split("::", n=1).str[-1]
    return df


def report(manifest: Path, output: Path | None) -> None:
    df = ensure_provenance(pd.read_csv(manifest))
    ids = df[["source", "source_sku_id", "raw_class_name"]].drop_duplicates().copy()
    ids["normalized_name"] = ids["raw_class_name"].map(normalize_name)
    groups = []
    for name, g in ids.groupby("normalized_name", sort=True):
        if not name or g["source"].nunique() < 2:
            continue
        groups.append(g.assign(candidate_group=name))
    if groups:
        result = pd.concat(groups, ignore_index=True)[
            ["candidate_group", "source", "source_sku_id", "raw_class_name"]
        ].sort_values(["candidate_group", "source"])
    else:
        result = pd.DataFrame(columns=["candidate_group", "source", "source_sku_id", "raw_class_name"])
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
        print(f"Wrote {len(result):,} candidate rows -> {output}")
    else:
        if result.empty:
            print("No exact normalized-name duplicates across sources were found.")
        else:
            print(result.to_string(index=False))
    print("NOTE: these are candidates only. Matching names do not prove the same physical SKU.")


def apply_aliases(manifest: Path, aliases_csv: Path, output: Path | None) -> None:
    df = ensure_provenance(pd.read_csv(manifest))
    aliases = pd.read_csv(aliases_csv)
    required = {"sku_id", "canonical_sku_id"}
    if not required.issubset(aliases.columns):
        raise SystemExit(f"aliases CSV must contain columns {sorted(required)}")
    mapping = dict(zip(aliases["sku_id"].astype(str), aliases["canonical_sku_id"].astype(str)))
    original = df["sku_id"].astype(str).copy()
    source_ids = df["source_sku_id"].astype(str)
    # Prefer immutable source ids, then allow mapping current ids for convenience.
    df["sku_id"] = [mapping.get(src, mapping.get(cur, cur)) for src, cur in zip(source_ids, original)]
    changed = int((df["sku_id"].astype(str) != original).sum())
    out = output or manifest
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Updated {changed:,} rows; {df['sku_id'].nunique():,} canonical identities -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect or explicitly canonicalize SKU identities across dataset sources.")
    sub = ap.add_subparsers(dest="command", required=True)

    rp = sub.add_parser("report", help="Report exact normalized class-name matches across sources as duplicate candidates.")
    rp.add_argument("--manifest", type=Path, required=True)
    rp.add_argument("--output", type=Path, default=None)

    aa = sub.add_parser("apply", help="Apply a manually verified sku_id -> canonical_sku_id CSV mapping.")
    aa.add_argument("--manifest", type=Path, required=True)
    aa.add_argument("--aliases-csv", type=Path, required=True)
    aa.add_argument("--output", type=Path, default=None, help="Defaults to updating --manifest in place")

    args = ap.parse_args()
    if args.command == "report":
        report(args.manifest, args.output)
    else:
        apply_aliases(args.manifest, args.aliases_csv, args.output)


if __name__ == "__main__":
    main()
