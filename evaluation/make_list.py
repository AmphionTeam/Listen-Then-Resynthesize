#!/usr/bin/env python3
"""Write the inference list of the Libri2Mix test set released with LauraTSE: one line per mixture,
"<id>\t<testset>/mix_clean/<id>.wav\t<testset>/aux_s1/<id>.wav" (target speaker s1, enrollment aux_s1).
  python evaluation/make_list.py --testset data/libri2mix_test --out data/libri2mix_test.tsv
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--testset", required=True, help="libri2mix_test directory (mix_clean, s1, aux_s1)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
root = os.path.abspath(args.testset)
ids = sorted(f[:-4] for f in os.listdir(os.path.join(root, "aux_s1")) if f.endswith(".wav"))
with open(args.out, "w") as f:
    for i in ids:
        f.write(f"{i}\t{root}/mix_clean/{i}.wav\t{root}/aux_s1/{i}.wav\n")
print(f"{len(ids)} mixtures -> {args.out}")
