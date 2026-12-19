"""Assign one subcaption to each detected panel.

    python run.py --captions captions.jsonl \
                  --boxes ../PanelSplitting/Refinement/measure3/boxes.jsonl \
                  --out OUT [--limit 100]

Joins caption records to panel records **on the resolved image path**, not on
fig_id: extract_captions.py takes fig_id from the nxml `id` attribute (`fig0005`)
while PanelSplitting takes it from the image filename stem (`gr5`), and those
disagree for most publishers.

Single-panel figures skip the model — the whole caption is the subcaption, and
there is nothing to separate.

Resume-safe: images already in subcaptions.jsonl are skipped.

Must run under the caption venv (transformers 4.x):
    $PYTHON
"""
import argparse
import json
import time
from pathlib import Path

from PIL import Image

from caption_split import load_model, split_captions_batch, SplitResult

# Figures whose generation stopped at the token cap are re-run at this larger cap.
# Raising the cap for everything costs 27% throughput to fix ~2% of figures, because
# a batch runs until its slowest member finishes; retrying just the capped ones costs
# ~5%. 3072 was measured to add nothing over 2048.
RETRY_TOKENS = 2048


def load_jsonl(p):
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-panels", type=int, default=12,
                    help="skip figures with more panels than this (context blowup)")
    ap.add_argument("--batch", type=int, default=8,
                    help="figures per batch; 8 measured optimal, 32+ OOMs on 40GiB")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "subcaptions.jsonl"
    done = {r["image"] for r in load_jsonl(out_path)} if out_path.exists() else set()

    caps = {r["image"]: r for r in load_jsonl(args.captions) if r.get("image")}
    print(f"{len(caps)} caption records")

    todo = []
    for rec in load_jsonl(args.boxes):
        img = rec.get("image")
        if not img or img in done or img not in caps or rec.get("error"):
            continue
        if rec["n_panels_found"] > args.max_panels:
            continue
        todo.append((rec, caps[img]))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} figures to process ({len(done)} already done)")
    if not todo:
        return

    multi = sum(1 for r, _ in todo if r["n_panels_found"] > 1)
    print(f"  {multi} multi-panel (need the model), {len(todo)-multi} single-panel")

    def record(rec, cap, res):
        return json.dumps({
            "image": rec["image"], "pmcid": rec["pmcid"],
            "fig_id_nxml": cap.get("fig_id"), "label": cap.get("label"),
            "caption": cap.get("caption") or "",
            "panels": [{"bbox": p["bbox"], "score": p["score"]} for p in rec["panels"]],
            **res.to_dict(),
        }) + "\n"

    single = [(r, c) for r, c in todo if len(r["panels"]) <= 1]
    multi = [(r, c) for r, c in todo if len(r["panels"]) > 1]
    # Sort by panel count so each batch is internally uniform. A batch is padded to
    # its longest member, so mixing a 2-panel figure with an 11-panel one wastes most
    # of the compute -- bucketing measured 0.178 -> 0.294 fig/s, a bigger win than the
    # batch size itself. It changes only which figures share a batch, never a prompt.
    multi.sort(key=lambda rc: -len(rc[0]["panels"]))

    model = tok = None
    t0 = time.perf_counter()
    n_ok = n_err = n_mismatch = n_capped = 0
    with out_path.open("a") as fh:
        for rec, cap in single:
            # nothing to separate; the caption belongs to the single panel
            caption = (cap.get("caption") or "").strip()
            fh.write(record(rec, cap, SplitResult(
                subcaptions=[caption] if caption else [], n_panels=len(rec["panels"]))))
        fh.flush()
        n_ok += len(single)

        for i in range(0, len(multi), args.batch):
            chunk = multi[i:i + args.batch]
            if model is None:
                model, tok = load_model(args.model or
                                        __import__("caption_split")._DEFAULT_MODEL,
                                        args.device)
                print("model loaded", flush=True)
            try:
                items = []
                for rec, cap in chunk:
                    figure = Image.open(rec["image"]).convert("RGB")
                    items.append((figure,
                                  [figure.crop(tuple(p["bbox"])) for p in rec["panels"]],
                                  cap.get("caption") or ""))
                results = split_captions_batch(model, tok, items)
                # second pass: only the figures cut off at the cap, at a larger one
                redo = [k for k, r in enumerate(results) if r.capped]
                if redo:
                    n_capped += len(redo)
                    for k, r in zip(redo, split_captions_batch(
                            model, tok, [items[k] for k in redo],
                            max_new_tokens=RETRY_TOKENS)):
                        results[k] = r
            except Exception as e:
                results = [SplitResult([], len(rec["panels"]),
                                       error=f"{type(e).__name__}:{str(e)[:120]}")
                           for rec, _ in chunk]

            for (rec, cap), res in zip(chunk, results):
                n_err += res.error is not None
                n_ok += res.error is None
                n_mismatch += res.truncated
                fh.write(record(rec, cap, res))
            fh.flush()

            done_n = len(single) + i + len(chunk)
            rate = done_n / (time.perf_counter() - t0)
            print(f"[{done_n}/{len(todo)}] ok={n_ok} err={n_err} "
                  f"count_mismatch={n_mismatch} capped_retried={n_capped}  "
                  f"{rate:.2f}/s  ETA {(len(todo)-done_n)/max(rate,1e-9)/3600:.1f}h",
                  flush=True)

    print(f"\ndone in {(time.perf_counter()-t0)/60:.1f} min → {out_path}")


if __name__ == "__main__":
    main()
