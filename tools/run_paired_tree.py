"""Pair manual and uptime tree runs and audit existing competition rankings."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

from organize_sig27 import data_files
from replay_sig27 import read
from run_uptime_dataset import CATEGORIES


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def competition(previous, out):
    cat = CATEGORIES[-1]
    folder = previous/"results"/cat/"competition/competition"
    expected = {i: csn for csn, (i, _) in data_files(previous/"inputs/competition"/cat, "label").items()
                if 50 <= i < 200}
    seen = set()
    cases = []
    confusion = Counter()
    for path in sorted((folder/"traces").rglob("result.json")):
        row = read(path)
        idx = row["case_idx"]
        csn = re.search(r"_label_(\d+)\.json$", row["label_file_path"])[1]
        if idx in seen or expected.get(idx) != csn or not row["groundtruth"]:
            raise ValueError(f"逐例身份或真值异常：{path}")
        seen.add(idx)
        failed = bool(row.get("error") or row.get("status") == "failed")
        if not failed and row.get("rank_v1") == 1:
            continue
        ranking = row.get("predicted_list_v1") or []
        first = "【执行失败】" if failed else ranking[0] if ranking else "【空排名】"
        truth = row["groundtruth"]
        confusion[(truth, first)] += 1
        cases.append(dict(index=idx, csn=csn, truth=truth, top1=first, rank=row.get("rank_v1"),
                          ranking=json.dumps(ranking, ensure_ascii=False), error=row.get("error"), trace=str(path)))
    metric, = [r for r in read(folder/"evaluation.json")["metrics"] if r["category"] == cat]
    if seen != set(expected) or len(cases) != 150-round(150*metric["top1"]):
        raise ValueError("逐例与汇总不一致")
    write_csv(out/"badcases.csv", ["index","csn","truth","top1","rank","ranking","error","trace"], cases)
    write_csv(out/"confusion.csv", ["truth","top1","count"],
              [dict(truth=t,top1=p,count=n) for (t,p),n in confusion.most_common()])
    print(f"competition Top1 未命中 {len(cases)} 条，含执行失败 {metric['failed_count']} 条", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--previous", default="uptime_v5zzw_3q")
    args = parser.parse_args()
    previous = args.root/"runs"/args.previous
    out = Path(mkdtemp(prefix="paired_tree_",dir=args.root/"runs"))
    print(out, flush=True)
    competition(previous, out)
    entry = Path(__file__).resolve().parents[1]/"run_tree_agent_evaluation.py"

    def run_category(item):
        lane, cat = item
        pair = f"{2*lane},{2*lane+1}"
        manual = args.root/"data/manual"/cat
        current = previous/"inputs/tree"/cat
        identities = [{csn:i for csn,(i,_) in data_files(folder,"label").items()} for folder in (manual,current)]
        if identities[0] != identities[1] or set(identities[0].values()) != set(range(200)):
            raise ValueError(f"{cat} 两套输入索引与 CSN 不一致")
        rows = []
        for name, dataset in [("manual",manual),("Dataset",current)]:
            dest = out/name/cat
            dest.mkdir(parents=True)
            cmd = [sys.executable,"-u",str(entry),"--mode","tree","--dataset-root",str(dataset),
                   "--output-dir",str(dest),"--import-top-level-sop","--ascend-devices",pair]
            if name == "Dataset":
                cmd += ["--selection-source","rounds","--selection-path",str(out/"manual"/cat/"tree")]
            with (dest/"run.log").open("w") as log:
                subprocess.run(cmd,cwd=entry.parent,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env={**os.environ,"ASCEND_RT_VISIBLE_DEVICES":pair,"VLLM_WORKER_MULTIPROC_METHOD":"spawn"})
            row, = [r for r in read(dest/"tree/evaluation.json")["metrics"] if r["category"] == cat]
            if row["evaluated_count"] != 150:
                raise ValueError(f"{name}/{cat} 评测数异常")
            rows.append(dict(dataset=name, **row))
        return rows

    with ThreadPoolExecutor(4) as pool:
        rows = [r for group in pool.map(run_category,enumerate(CATEGORIES)) for r in group]
    write_csv(out/"summary.csv", ["dataset","category","evaluated_count","failed_count","top1","top3","top5","mrr"],rows)
    print(out/"summary.csv", flush=True)


if __name__ == "__main__":
    main()
