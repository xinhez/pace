# PaCE: A Concept-Based Interpretability Benchmark for Pathology Foundation Models

**ICLR 2027**

Xinhe Zhang, Bojan Karlaš, Minjun Kim, Arnau Marin-Llobet, Pengfei Jin, Yichen Wu, Na Li, Yevgeniy Semenov, Quanzheng Li

[Project page](https://xinhez.github.io/pace/) · [Paper](https://arxiv.org/abs/2612.32435) · [Dataset](https://huggingface.co/datasets/xinhez/PaCE) · [Code](https://github.com/xinhez/pace)

PaCE (Pathology Concept Examples) compares pathology foundation models in one
space of named morphology factors: what their features encode, and what their
downstream predictors use. This repository holds the tools and the project page.

## Install

```bash
pip install -r requirements.txt
```

Every tool takes its inputs as arguments. Where a module needs a directory it
names the environment variable for it and says so if it is unset.

## accessibility — is a factor represented?

One logistic probe per factor on panel embeddings, group-disjoint folds.

```bash
python accessibility/probe.py --embeddings DATA/embeddings \
    --labels DATA/embeddings/labels.jsonl --out results/
python accessibility/collect.py results/
```

To benchmark an encoder of your own:

```bash
python accessibility/embed.py --images DATA/images \
    --model hf-hub:MahmoodLab/UNI2-h --out mine/uni2.npy
python accessibility/probe.py --embeddings mine \
    --labels DATA/embeddings/labels.jsonl --out results/
```

`--model` takes a timm hub reference or a `transformers` image model id.
`--models`, `--group-key`, `--masks`, `--folds` and `--seed` are described in
`--help`.

## sensitivity — does a predictor use it?

Erase a factor from the representation, re-run the frozen classifier.

```bash
python sensitivity/train_target.py --encoder uni_v2 --feat_dir FEATS --in_dim 1536
python sensitivity/leace_intervene.py --encoder uni_v2 --feat_dir FEATS --in_dim 1536
python sensitivity/leace_summary.py
```

`FEATS` is a directory of per-slide `.h5` features. Alternatives to erasure, on
the same frozen predictor: `concept_deletion.py` removes the patches carrying the
factor, `concept_selection.py` keeps only the top-k. Run `patch_artifacts.py`
once per encoder and every deletion budget is free afterwards.

## concept — predict from factor scores

```bash
python concept/fit_probes.py --encoder uni_v2
python concept/score_patches.py --dataset tiger --encoder uni_v2
python concept/run_vm.py --method pcbm --endpoint relapse --encoder uni_v2
```

`fit_probes.py` freezes the factor probes with shuffled and random controls;
`score_patches.py` caches a per-patch score per slide. `--method abmil` is the
raw-feature baseline.

## pipeline — build a dataset

```bash
python pipeline/panel_splitting/run.py FIGURES_DIR --out OUT
python pipeline/caption_decomposition/extract_captions.py --out captions.jsonl
python pipeline/caption_decomposition/run.py --captions captions.jsonl --boxes OUT/boxes.jsonl
python pipeline/panel_filtering/map_pmids.py --gate OUT/boxes.jsonl --out work/pmcid_pmid.tsv
python pipeline/panel_filtering/fetch_mesh.py --map work/pmcid_pmid.tsv --out work/mesh.jsonl
python pipeline/panel_filtering/filter_panels.py --gate OUT/boxes.jsonl --mesh work/mesh.jsonl
python pipeline/assertion/run_assert.py greedy assert_in.jsonl OUT --shard 0 --of 4
python pipeline/assertion/merge_all.py assert_in.jsonl out.jsonl OUT
```

Each stage reads the previous stage's JSONL. Assertion labels each panel/factor
pair present or absent and is shardable; `merge_all.py` asserts the union covers
the input. `pipeline/factor_terms.json` holds the factor terms and their guards.
Set `NCBI_API_KEY` to raise the PubMed rate ceiling from 3/s to 10/s.

## How to cite

```
@inproceedings{zhang2027pace,
  title={A Concept-Based Interpretability Benchmark for Pathology Foundation Models},
  author={Zhang, Xinhe and Karla{\v{s}}, Bojan and Kim, Minjun and Marin-Llobet, Arnau and Jin, Pengfei and Wu, Yichen and Li, Na and Semenov, Yevgeniy and Li, Quanzheng},
  booktitle={International Conference on Learning Representations},
  year={2027},
  eprint={2612.32435},
  archivePrefix={arXiv}
}
```

## License and Terms of Use

ⓒ Mass General Brigham. This repository is released under the
[CC-BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/deed.en)
license and may only be used for non-commercial, academic research purposes with
proper attribution. Any commercial use, sale, or other monetization of this
repository and its derivatives is prohibited and requires prior approval. Patent
applications relating to this work have been or may be filed; no patent rights are
licensed. If you are a commercial entity, please contact the corresponding author
or the Mass General Brigham Innovation Office.

