#!/usr/bin/env python3
"""Prepare and verify all 8 benchmark datasets for FRMA-KD linguistic steganalysis.

Datasets generated under final_paper/data/<name>/{train,val,test}.csv + manifest.json:
1. Cross-corpus VAE-Stega (IEEE TIFS 2021):
   - movie_ac, news_ac, twitter_ac  (imported from lab03 verified splits, 2800/800/400)
2. Multi-algorithm GS-Llama / IMDB (Bai et al. 2024; ADG ACL 2021):
   - imdb_ac, imdb_hc5, imdb_adg    (4000 each, 2800/800/400, disjoint cover splits)
3. Mixed complex AIGC scenarios (matching LS-G/C Table IV protocol):
   - corpus_mix (Movie + News + Twitter)
   - algo_mix   (AC + HC5 + ADG, guaranteed zero cross-algorithm cover leakage)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

HTML_RE = re.compile(r"<[^>]+>|br\s+br|&\w+;", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return WS_RE.sub(" ", text.strip().lower())


def clean_line(text: str, min_words: int = 5, max_words: int = 80) -> str | None:
    s = WS_RE.sub(" ", text.strip())
    if not s:
        return None
    if HTML_RE.search(s):
        return None
    words = s.split(" ")
    if len(words) < min_words or len(words) > max_words:
        return None
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "label", "source"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def verify_no_leakage(
    train_rows: Sequence[Dict[str, object]],
    val_rows: Sequence[Dict[str, object]],
    test_rows: Sequence[Dict[str, object]],
) -> Dict[str, int]:
    tr = {normalize_text(str(r["text"])) for r in train_rows}
    va = {normalize_text(str(r["text"])) for r in val_rows}
    te = {normalize_text(str(r["text"])) for r in test_rows}
    leak = {
        "train_val": len(tr & va),
        "train_test": len(tr & te),
        "val_test": len(va & te),
    }
    if any(v > 0 for v in leak.values()):
        raise RuntimeError(f"Data leakage detected: {leak}")
    return leak


def save_dataset(
    out_dir: Path,
    name: str,
    meta: Dict[str, object],
    train_rows: List[Dict[str, object]],
    val_rows: List[Dict[str, object]],
    test_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    leak = verify_no_leakage(train_rows, val_rows, test_rows)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Assign contiguous integer IDs per split for exact offline teacher cache indexing
    for split_rows in (train_rows, val_rows, test_rows):
        for idx, r in enumerate(split_rows):
            r["id"] = idx

    files = {}
    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        p = out_dir / f"{split_name}.csv"
        write_split_csv(p, split_rows)
        n_cover = sum(1 for r in split_rows if int(r["label"]) == 0)
        n_stego = sum(1 for r in split_rows if int(r["label"]) == 1)
        files[split_name] = {
            "path": p.name,
            "total": len(split_rows),
            "cover": n_cover,
            "stego": n_stego,
            "sha256": sha256_file(p),
        }

    manifest = {
        "name": name,
        **meta,
        "leakage": leak,
        "splits": files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def import_vae_stega(lab03_data_dir: Path, out_root: Path) -> Dict[str, Dict[str, List[Dict[str, object]]]]:
    """Import verified VAE-Stega Movie/News/Twitter splits from lab03."""
    imported: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for corpus in ("movie", "news", "twitter"):
        src_dir = lab03_data_dir / f"lsgc_{corpus}_ac_721"
        ds_name = f"{corpus}_ac"
        splits: Dict[str, List[Dict[str, object]]] = {}
        for sp in ("train", "val", "test"):
            rows: List[Dict[str, object]] = []
            with (src_dir / f"{sp}.csv").open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(
                        {
                            "id": 0,
                            "text": row["text"].strip(),
                            "label": int(row["label"]),
                            "source": ds_name,
                        }
                    )
            splits[sp] = rows
        save_dataset(
            out_root / ds_name,
            ds_name,
            {
                "benchmark": "VAE-Stega (IEEE TIFS 2021)",
                "corpus": corpus,
                "algorithm": "AC",
                "origin": str(src_dir),
            },
            splits["train"],
            splits["val"],
            splits["test"],
        )
        imported[ds_name] = splits
    return imported


def load_unique_clean_lines(path: Path, min_words: int = 5, max_words: int = 80) -> List[str]:
    seen = set()
    out: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = clean_line(line, min_words=min_words, max_words=max_words)
            if c is None:
                continue
            norm = normalize_text(c)
            if norm not in seen:
                seen.add(norm)
                out.append(c)
    return out


def build_gs_llama_imdb(
    gs_data_dir: Path,
    out_root: Path,
    seed: int = 3407,
    per_class: int = 2000,
) -> Dict[str, Dict[str, List[Dict[str, object]]]]:
    """Build imdb_ac, imdb_hc5, imdb_adg with strictly disjoint cover splits across algorithms."""
    rng = random.Random(seed)
    algos = ("ac", "hc5", "adg")

    # Pool all covers across algorithms and split ONCE into disjoint 7:2:1 pools
    # so algo_mix has zero cover leakage across train/val/test.
    cover_pool_map: Dict[str, str] = {}
    for algo in algos:
        for c in load_unique_clean_lines(gs_data_dir / algo / "cover.txt"):
            norm = normalize_text(c)
            if norm not in cover_pool_map:
                cover_pool_map[norm] = c

    # Remove any cover that collides with any stego across algorithms
    stego_by_algo: Dict[str, List[str]] = {}
    all_stego_norms = set()
    for algo in algos:
        stegos = load_unique_clean_lines(gs_data_dir / algo / "stego.txt")
        stego_by_algo[algo] = stegos
        all_stego_norms.update(normalize_text(s) for s in stegos)

    clean_covers = [c for norm, c in cover_pool_map.items() if norm not in all_stego_norms]
    rng.shuffle(clean_covers)

    n_cover_total = len(clean_covers)
    n_c_train = int(n_cover_total * 0.7)
    n_c_val = int(n_cover_total * 0.2)
    cover_splits_master = {
        "train": clean_covers[:n_c_train],
        "val": clean_covers[n_c_train : n_c_train + n_c_val],
        "test": clean_covers[n_c_train + n_c_val :],
    }

    split_counts = {
        "train": int(per_class * 0.7),  # 1400 per class -> 2800 total
        "val": int(per_class * 0.2),    # 400 per class  -> 800 total
        "test": per_class - int(per_class * 0.7) - int(per_class * 0.2),  # 200 per class -> 400 total
    }

    built: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for algo_idx, algo in enumerate(algos):
        algo_rng = random.Random(seed + 100 * (algo_idx + 1))
        ds_name = f"imdb_{algo}"

        # Filter stegos unique to this algo and not colliding with covers
        stegos = [s for s in stego_by_algo[algo] if normalize_text(s) not in cover_pool_map]
        algo_rng.shuffle(stegos)
        assert len(stegos) >= per_class, f"Not enough clean stegos for {algo}: {len(stegos)}"

        stego_splits = {
            "train": stegos[: split_counts["train"]],
            "val": stegos[split_counts["train"] : split_counts["train"] + split_counts["val"]],
            "test": stegos[
                split_counts["train"] + split_counts["val"] : split_counts["train"]
                + split_counts["val"]
                + split_counts["test"]
            ],
        }

        splits: Dict[str, List[Dict[str, object]]] = {}
        for sp in ("train", "val", "test"):
            c_pool = list(cover_splits_master[sp])
            algo_rng.shuffle(c_pool)
            n_sp = split_counts[sp]
            assert len(c_pool) >= n_sp, f"Not enough covers in {sp}: {len(c_pool)} < {n_sp}"
            rows = [
                {"id": 0, "text": t, "label": 0, "source": ds_name} for t in c_pool[:n_sp]
            ] + [
                {"id": 0, "text": t, "label": 1, "source": ds_name} for t in stego_splits[sp]
            ]
            algo_rng.shuffle(rows)
            splits[sp] = rows

        save_dataset(
            out_root / ds_name,
            ds_name,
            {
                "benchmark": "GS-Llama / IMDB (Bai et al. 2024; ADG ACL 2021)",
                "corpus": "imdb",
                "algorithm": algo.upper(),
                "seed": seed,
            },
            splits["train"],
            splits["val"],
            splits["test"],
        )
        built[ds_name] = splits
    return built


def build_mixed_dataset(
    name: str,
    sources: Dict[str, Dict[str, List[Dict[str, object]]]],
    out_root: Path,
    meta: Dict[str, object],
    seed: int = 3407,
    target_per_class: Tuple[int, int, int] = (1400, 400, 200),
) -> None:
    """Mix multiple source datasets proportionally per split while deduplicating."""
    rng = random.Random(seed)
    source_names = sorted(sources.keys())
    k = len(source_names)
    split_targets = {"train": target_per_class[0], "val": target_per_class[1], "test": target_per_class[2]}

    mixed_splits: Dict[str, List[Dict[str, object]]] = {}
    for sp in ("train", "val", "test"):
        n_cls = split_targets[sp]
        base_q, rem = divmod(n_cls, k)
        seen_norms = set()
        rows: List[Dict[str, object]] = []

        for label in (0, 1):
            for idx, sname in enumerate(source_names):
                quota = base_q + (1 if idx < rem else 0)
                candidates = [r for r in sources[sname][sp] if int(r["label"]) == label]
                rng.shuffle(candidates)
                picked = 0
                for r in candidates:
                    norm = normalize_text(str(r["text"]))
                    if norm in seen_norms:
                        continue
                    seen_norms.add(norm)
                    rows.append(
                        {
                            "id": 0,
                            "text": r["text"],
                            "label": label,
                            "source": sname,
                        }
                    )
                    picked += 1
                    if picked >= quota:
                        break
                assert picked == quota, f"{name}/{sp} label={label} {sname}: picked {picked} < {quota}"

        rng.shuffle(rows)
        mixed_splits[sp] = rows

    save_dataset(
        out_root / name,
        name,
        {**meta, "sources": source_names, "seed": seed},
        mixed_splits["train"],
        mixed_splits["val"],
        mixed_splits["test"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 8 benchmark datasets for FRMA-KD.")
    parser.add_argument(
        "--lab03-dir",
        type=Path,
        default=Path("/Users/jack/Code/schoolwork/digital_content_security/experiments/lab03_steganalysis"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/jack/Code/schoolwork/digital_content_security/final_paper/data"),
    )
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    vae_datasets = import_vae_stega(args.lab03_dir / "outputs" / "data", args.out_dir)
    gs_datasets = build_gs_llama_imdb(
        args.lab03_dir / "reference" / "Linguistic-Steganalysis-with-LLMs-main" / "data",
        args.out_dir,
        seed=args.seed,
    )

    build_mixed_dataset(
        "corpus_mix",
        vae_datasets,
        args.out_dir,
        {"benchmark": "Mixed Cross-Corpus (VAE-Stega Movie+News+Twitter)"},
        seed=args.seed + 1,
    )
    build_mixed_dataset(
        "algo_mix",
        gs_datasets,
        args.out_dir,
        {"benchmark": "Mixed Multi-Algorithm (IMDB AC+HC5+ADG)"},
        seed=args.seed + 2,
    )

    print("All 8 datasets prepared and verified with zero leakage:")
    for ds_dir in sorted(args.out_dir.iterdir()):
        mf = ds_dir / "manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text(encoding="utf-8"))
            sp = m["splits"]
            print(
                f"  - {m['name']:12s}: train={sp['train']['total']} "
                f"val={sp['val']['total']} test={sp['test']['total']} "
                f"leak={m['leakage']}"
            )


if __name__ == "__main__":
    main()
