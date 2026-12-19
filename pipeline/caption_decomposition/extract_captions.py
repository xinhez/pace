"""Extract figure captions and their image paths from the corpus nxml.

    python extract_captions.py --out captions.jsonl [--articles 5000] [--seed 0]
    python extract_captions.py --out captions.jsonl --pmcids PMC123,PMC456

One record per <fig>: pmcid, fig_id, label, caption, href, image (resolved path).

Two traps this deliberately avoids, both of which previously produced genuinely
mismatched caption/image pairs:

  1. hrefs in *package* nxml carry no file extension (EFetch XML does), so the
     href has to be tried verbatim first and then as a glob `href.*`.
  2. `Path(href).stem` is wrong: hrefs legitimately contain dots
     (`CRIDM2015-750491.003`), and .stem strips the `.003`, after which a glob
     matches every figure in the article and an arbitrary image gets paired with
     the caption.

So the href is used verbatim and never parsed for an extension.
"""

import argparse
import json
import random
import sqlite3
import time
from multiprocessing import Pool
from pathlib import Path
from xml.etree import ElementTree as ET
import os

LEDGER = Path(os.environ.get("PACE_LEDGER", "ledger.sqlite"))
XML = Path(os.environ.get("PACE_XML", "xml"))
FIG = (Path(os.environ.get("PACE_WORK",".")) / "work/database") / "raw" / "fig"
XLINK = "{http://www.w3.org/1999/xlink}href"
# a JPEG/PNG rendering beats the GIF of the same figure
EXT_RANK = {".jpg": 0, ".jpeg": 0, ".png": 1, ".tif": 2, ".tiff": 2, ".bmp": 3, ".gif": 4}


def bucket(pmcid):
    p = pmcid.upper().replace("PMC", "").zfill(9)
    return f"PMC{p[:4]}00000-{p[:4]}99999"


def resolve_image(pmcid, href):
    """Find the file an nxml href points at. Exact match first, then `href.*`."""
    d = FIG / bucket(pmcid) / pmcid
    if not href or not d.is_dir():
        return None
    exact = d / href
    if exact.exists():
        return exact
    cands = [p for p in d.glob(href + ".*") if p.suffix.lower() in EXT_RANK]
    if not cands:
        return None
    return sorted(cands, key=lambda p: EXT_RANK[p.suffix.lower()])[0]


def text_of(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def figures_in(path, pmcid):
    """Yield one record per <fig> in an article."""
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return
    for fig in root.iter("fig"):
        # <graphic> may sit directly under <fig> or inside <alternatives>
        graphics = [g.get(XLINK) for g in fig.iter("graphic") if g.get(XLINK)]
        href = graphics[0] if graphics else None
        img = resolve_image(pmcid, href) if href else None
        yield {
            "pmcid": pmcid,
            "fig_id": fig.get("id") or "",
            "label": text_of(fig.find("label")),
            "caption": text_of(fig.find("caption")),
            "href": href,
            "n_graphics": len(graphics),
            "image": str(img) if img else None,
        }


def _one(pmcid):
    """Worker: parse one article, return its <fig> records."""
    p = XML / bucket(pmcid) / f"{pmcid}.nxml"
    if not p.exists():
        return []
    return list(figures_in(p, pmcid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--articles", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pmcids", help="comma-separated, overrides --articles")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel XML readers. Serial runs at ~61 figures/s because "
                         "it waits on Weka for every one of 474k files; the parse "
                         "itself is cheap, so this is almost pure I/O latency.")
    args = ap.parse_args()

    if args.pmcids:
        pmcids = [p.strip() for p in args.pmcids.split(",") if p.strip()]
    else:
        con = sqlite3.connect(LEDGER)
        rows = [r[0] for r in con.execute(
            "select pmcid from article where status='archived' "
            "and (retracted is null or retracted != 'yes')")]
        pmcids = random.Random(args.seed).sample(rows, min(args.articles, len(rows)))
    print(f"{len(pmcids)} articles")

    n_fig = n_img = n_cap = 0
    t0 = time.perf_counter()
    with open(args.out, "w") as fh, Pool(args.workers) as pool:
        for i, recs in enumerate(pool.imap_unordered(_one, pmcids, chunksize=64), 1):
            for rec in recs:
                n_fig += 1
                n_img += rec["image"] is not None
                n_cap += bool(rec["caption"])
                fh.write(json.dumps(rec) + "\n")
            if i % 5000 == 0:
                el = time.perf_counter() - t0
                eta = (len(pmcids) - i) / max(i / el, 1e-9) / 3600
                print(f"  {i}/{len(pmcids)} articles, {n_fig} figures, "
                      f"{i/el:.0f} art/s, ETA {eta:.1f}h", flush=True)

    print(f"figures: {n_fig}")
    print(f"  with caption : {n_cap} ({100*n_cap/max(n_fig,1):.1f}%)")
    print(f"  image found  : {n_img} ({100*n_img/max(n_fig,1):.1f}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
