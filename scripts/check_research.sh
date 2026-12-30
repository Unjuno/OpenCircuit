#!/usr/bin/env bash
# Run from repository root. No model files needed.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python verify.py
(cd experiments/12 && python verify.py)
(cd experiments/13 && python -m unittest)
python scripts/verify_screens.py
(cd experiments/17 && python -m unittest && python verify.py)
(cd experiments/18 && python -m unittest)
# Recount the diagnostics in a clean temporary tree to preserve snapshots.
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mkdir -p "$d"/{13,14,15,16,17,18}
for phase in 13 14 15; do
    cp experiments/$phase/{audit.csv,summary.json} "$d/$phase/"
done
cp experiments/16/run.py "$d/16/"
cp experiments/17/audit.csv "$d/17/"
cp experiments/18/{run.py,agreement.csv} "$d/18/"
for phase in 16 18; do
    (cd "$d/$phase" && python run.py)
    cmp "$d/$phase/results.csv" "experiments/$phase/results.csv"
done
for phase in 19 20 21 22; do
    mkdir "$d/$phase"
    cp experiments/$phase/{audit.csv,evaluate.py} "$d/$phase/"
    (cd "$d/$phase" && python evaluate.py)
    for file in results.csv summary.json; do
        cmp "$d/$phase/$file" "experiments/$phase/$file"
    done
done
python scripts/verify_retrieval.py
(cd experiments/23 && python verify.py)
mkdir "$d/23" "$d/24"
cp experiments/23/{audit.csv,choices.csv} "$d/23/"
cp experiments/24/run.py "$d/24/"
(cd "$d/24" && python run.py)
for f in router single; do cmp "$d/24/$f.csv" "experiments/24/$f.csv"; done
(cd experiments/25 && python verify.py)
(cd experiments/26 && python verify.py)
python scripts/verify_shift.py
for phase in 31 32; do
    mkdir "$d/$phase"
    cp experiments/$phase/{evaluate.py,audit.csv} "$d/$phase/"
    (cd "$d/$phase" && python evaluate.py)
    for file in results.csv summary.json; do
        cmp "$d/$phase/$file" "experiments/$phase/$file"
    done
done
(cd experiments/27 && python verify.py)
(cd experiments/33 && python verify.py)
for phase in 33 34 35 36; do
    mkdir "$d/$phase"
    cp experiments/$phase/{audit.csv,config.yaml,evaluate.py} "$d/$phase/"
    (cd "$d/$phase" && python evaluate.py)
    for file in results.csv summary.json; do
        cmp "$d/$phase/$file" "experiments/$phase/$file"
    done
done
(cd experiments/37 && python verify.py)
(cd experiments/38 && python verify.py)
(cd experiments/39 && python verify.py)
(cd experiments/40 && python verify.py)
(cd experiments/41 && python verify.py)
(cd experiments/42 && python verify.py)
(cd experiments/43 && python evaluate.py)
(cd experiments/44 && python -m unittest && python evaluate.py)
(cd experiments/45 && python -m unittest && python evaluate.py)
(cd experiments/46 && python evaluate.py)
(cd experiments/47 && python evaluate.py)
(cd experiments/48 && python -m unittest && python evaluate.py)
(cd experiments/50 && python evaluate.py)
(cd experiments/49 && python -m unittest && python evaluate.py)
(cd experiments/53 && python -m unittest && python evaluate.py)
(cd experiments/51 && python -m unittest && python evaluate.py)
(cd experiments/54 && python -m unittest && python evaluate.py)
(cd experiments/52 && python evaluate.py)
(cd experiments/55 && python -m unittest && python evaluate.py)
(cd experiments/56 && python -m unittest && python evaluate.py)
(cd experiments/57 && python -m unittest && python evaluate.py)
(cd experiments/58 && python -m unittest && python evaluate.py)
(cd experiments/59 && python -m unittest && python evaluate.py)
(cd experiments/60 && python -m unittest && python evaluate.py)
(cd experiments/61 && python evaluate.py)
(cd experiments/62 && python evaluate.py)
(cd experiments/63 && python evaluate.py)
(cd experiments/64 && python -m unittest && python evaluate.py)
(cd experiments/65 && python -m unittest && python evaluate.py)
(cd experiments/66 && python -m unittest && python evaluate.py)
(cd experiments/67 && python evaluate.py)
(cd experiments/68 && python -m unittest && python evaluate.py)
(cd experiments/69 && python -m unittest && python evaluate.py)
(cd experiments/70 && python -m unittest && python evaluate.py)
(cd experiments/71 && python -m unittest && python evaluate.py)
(cd experiments/72 && python -m unittest && python evaluate.py)
(cd experiments/73 && python evaluate.py)
(cd experiments/75 && python -m unittest && python evaluate.py)
(cd experiments/74 && python -m unittest && python evaluate.py)
(cd experiments/78 && python -m unittest && python evaluate.py)
(cd experiments/76 && python -m unittest && python evaluate.py)
(cd experiments/80 && python -m unittest && python evaluate.py)
(cd experiments/77 && python -m unittest && python evaluate.py)
(cd experiments/81 && python -m unittest && python evaluate.py)
(cd experiments/83 && python -m unittest && python evaluate.py)
python scripts/retrieval_cost.py
(cd experiments/79 && python -m unittest && python evaluate.py)
(cd experiments/82 && python -m unittest && python evaluate.py)
(cd experiments/84 && python -m unittest && python evaluate.py)
(cd experiments/87 && python -m unittest && python evaluate.py)
(cd experiments/86 && python -m unittest && python evaluate.py)
(cd experiments/85 && python -m unittest && python evaluate.py)
(cd experiments/88 && python -m unittest && python evaluate.py)
(cd experiments/89 && python -m unittest && python evaluate.py)
(cd experiments/90 && python -m unittest && python evaluate.py)
(cd experiments/91 && python -m unittest && python evaluate.py)
(cd experiments/92 && python -m unittest && python evaluate.py)
(cd experiments/93 && python -m unittest && python evaluate.py)
(cd experiments/94 && python -m unittest && python evaluate.py)
(cd experiments/95 && python -m unittest && python evaluate.py)
(cd experiments/96 && python -m unittest && python evaluate.py)
(cd experiments/97 && python -m unittest && python evaluate.py)
(cd experiments/98 && python -m unittest && python evaluate.py)
(cd experiments/100 && python -m unittest && python evaluate.py)
(cd experiments/99 && python -m unittest && python evaluate.py)
(cd experiments/101 && python -m unittest && python evaluate.py)
(cd experiments/102 && python -m unittest && python evaluate.py)
(cd experiments/103 && python -m unittest && python evaluate.py)
(cd experiments/104 && python -m unittest && python evaluate.py)
(cd experiments/106 && python -m unittest && python evaluate.py)
(cd experiments/105 && python -m unittest && python evaluate.py)
(cd experiments/107 && python -m unittest && python evaluate.py)
(cd experiments/108 && python -m unittest && python evaluate.py)
(cd experiments/109 && python -m unittest && python evaluate.py)
(cd experiments/110 && python -m unittest && python evaluate.py)
(cd experiments/111 && python -m unittest && python evaluate.py)
(cd experiments/112 && python -m unittest && python evaluate.py)
(cd experiments/113 && python -m unittest && python evaluate.py)
(cd experiments/114 && python -m unittest && python evaluate.py)
(cd experiments/115 && python -m unittest && python evaluate.py)
(cd experiments/116 && python -m unittest && python evaluate.py)
(cd experiments/117 && python -m unittest && python evaluate.py)
(cd experiments/118 && python -m unittest && python evaluate.py)
(cd experiments/119 && python -m unittest && python evaluate.py)
(cd experiments/120 && python -m unittest && python evaluate.py)
(cd experiments/121 && python -m unittest && python evaluate.py)
(cd experiments/122 && python -m unittest && python evaluate.py)
(cd experiments/123 && python -m unittest && python evaluate.py)
(cd experiments/124 && python -m unittest && python evaluate.py)
(cd experiments/125 && python -m unittest && python evaluate.py)
(cd experiments/126 && python -m unittest && python evaluate.py)
(cd experiments/127 && python -m unittest && python evaluate.py)
(cd experiments/128 && python -m unittest && python evaluate.py)
(cd experiments/129 && python -m unittest && python evaluate.py)
(cd experiments/130 && python -m unittest && python evaluate.py)
(cd experiments/131 && python -m unittest && python evaluate.py)
(cd experiments/132 && python -m unittest && python evaluate.py)
(cd experiments/133 && python -m unittest && python evaluate.py)
(cd experiments/134 && python -m unittest && python evaluate.py)
(cd experiments/135 && python -m unittest && python evaluate.py)
(cd experiments/136 && python -m unittest && python evaluate.py)
(cd experiments/137 && python -m unittest && python evaluate.py)
(cd experiments/138 && python -m unittest && python evaluate.py)
(cd experiments/139 && python -m unittest && python evaluate.py)
(cd experiments/140 && python -m unittest && python evaluate.py)
(cd experiments/141 && python -m unittest && python evaluate.py)
(cd experiments/142 && python -m unittest && python evaluate.py)
(cd experiments/143 && python -m unittest && python evaluate.py)
(cd experiments/144 && python -m unittest)
(cd experiments/145 && python -m unittest && python evaluate.py)
(cd experiments/146 && python -m unittest && python evaluate.py)
(cd experiments/147 && python -m unittest && python evaluate.py)
(cd experiments/148 && python -m unittest && python evaluate.py)
(cd experiments/149 && python -m unittest && python evaluate.py)
(cd experiments/145 && python -m unittest && python evaluate.py)
(cd experiments/146 && python -m unittest && python evaluate.py)
(cd experiments/147 && python -m unittest && python evaluate.py)
(cd experiments/148 && python -m unittest && python evaluate.py)
(cd experiments/149 && python -m unittest && python evaluate.py)
(cd experiments/150 && python -m unittest && python evaluate.py)
(cd experiments/151 && python -m unittest && python evaluate.py)
(cd experiments/152 && python -m unittest && python evaluate.py)
(cd experiments/153 && python -m unittest && python evaluate.py)
(cd experiments/154 && python -m unittest && python evaluate.py)
(cd experiments/155 && python -m unittest && python evaluate.py)
(cd experiments/156 && python -m unittest && python evaluate.py)
(cd experiments/157 && python -m unittest && python evaluate.py)
(cd experiments/158 && python -m unittest && python evaluate.py)
(cd experiments/159 && python -m unittest && python evaluate.py)
(cd experiments/160 && python -m unittest && python evaluate.py)
(cd experiments/161 && python -m unittest && python evaluate.py)
(cd experiments/162 && python -m unittest && python evaluate.py)
(cd experiments/163 && python -m unittest && python evaluate.py)
(cd experiments/164 && python -m unittest && python evaluate.py)
(cd experiments/165 && python -m unittest && python evaluate.py)
(cd experiments/166 && python -m unittest && python evaluate.py)
(cd experiments/167 && python -m unittest && python evaluate.py)
(cd experiments/168 && python -m unittest && python evaluate.py)
(cd experiments/169 && python -m unittest && python evaluate.py)
(cd experiments/170 && python -m unittest && python evaluate.py)
(cd experiments/171 && python -m unittest && python evaluate.py)
(cd experiments/172 && python -m unittest && python evaluate.py)
(cd experiments/173 && python -m unittest && python evaluate.py)
(cd experiments/174 && python -m unittest && python evaluate.py)
(cd experiments/175 && python -m unittest && python evaluate.py)
(cd experiments/176 && python -m unittest && python evaluate.py)
(cd experiments/177 && python -m unittest && python evaluate.py)
(cd experiments/178 && python -m unittest && python evaluate.py)
(cd experiments/179 && python -m unittest && python evaluate.py)
(cd experiments/180 && python -m unittest && python evaluate.py)
(cd experiments/181 && python -m unittest && python evaluate.py)
(cd experiments/182 && python -m unittest && python evaluate.py)
(cd experiments/183 && python -m unittest && python evaluate.py)
(cd experiments/184 && python -m unittest && python evaluate.py)
(cd experiments/185 && python -m unittest && python evaluate.py)
(cd experiments/186 && python -m unittest && python evaluate.py)
(cd experiments/187 && python -m unittest && python evaluate.py)
(cd experiments/188 && python -m unittest && python evaluate.py)
(cd experiments/189 && python -m unittest && python evaluate.py)
(cd experiments/190 && python -m unittest && python evaluate.py)
(cd experiments/191 && python -m unittest && python evaluate.py)
(cd experiments/192 && python -m unittest && python evaluate.py)
(cd experiments/193 && python -m unittest && python evaluate.py)
(cd experiments/194 && python -m unittest && python evaluate.py)
(cd experiments/195 && python -m unittest && python evaluate.py)
(cd experiments/196 && python -m unittest && python evaluate.py)
(cd experiments/197 && python -m unittest && python evaluate.py)
(cd experiments/198 && python -m unittest && python evaluate.py)
