#!/bin/bash
# all 12 runs, skips the ones already done
PY=${PY:-.venv/Scripts/python}
for s in 0 1 2; do
    for loss in contrastive distill; do
        for data in clean raw; do
            name=${data}_${loss}_s$s
            [ -f "results/train_$name.json" ] && continue
            sim=-1; [ $data = clean ] && sim=0.7
            $PY train.py --name "$name" --loss $loss --min-sim $sim --seed $s > "logs/$name.log" 2>&1 || echo "FAILED $name"
        done
    done
done
echo "ALL DONE: $(ls results/train_*_s*.json | wc -l) runs"
