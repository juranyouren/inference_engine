"""Verify the archived Dataset and compare tree uptime feature encodings on CPU."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.common import IndexedCaseReader
from inference.metrics import calculate_metrics
from inference.tree import run_tree_once
from organize_sig27 import data_files
from run_uptime_dataset import CATEGORIES, make_dataset, read, save
from sig27_run_directory import new_run


def telemetry(label):
    # The historical evaluation launcher overlays these scoring and SOP fields.
    metadata = {"sop", "root_cause", "root_cause_candidates"}
    return ({k:v for k,v in label.items() if k not in metadata | {"semantic_labels"}},
            {k:v for k,v in label["semantic_labels"].items() if k not in metadata})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--fixed-run", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root/"Dataset").is_dir():
        parser.error("缺少作为校验基准的 SIG27/Dataset")
    runs = root/"runs"
    out = new_run(runs, "Tree_运行时间字符串对照")
    print(out, flush=True)
    source = args.labels or root/"archive/datasets/RCA_Labels"
    dataset = make_dataset(source, root, out)
    inputs = runs/"uptime_v5zzw_3q/inputs/tree"
    for cat in CATEGORIES:
        a, b = [data_files(p/cat, "label") for p in (dataset, inputs)]
        if a.keys() != b.keys():
            raise ValueError(f"评测输入 CSN 不匹配：{cat}")
        for csn, (i, path) in a.items():
            j, other = b[csn]
            if i != j or telemetry(read(path)) != telemetry(read(other)):
                raise ValueError(f"评测输入证据不匹配：{cat}/{csn}")
    print("800 份 Dataset 文件重建一致，tree 评测输入已按 CSN 核对", flush=True)
    fixed = args.fixed_run
    if fixed is None:
        candidates = sorted(runs.glob("Dataset_tree_固定日志与8项KPI_*"), reverse=True)
        fixed = next((p for p in candidates if all((p/"结果"/c/"predictions.json").is_file()
                                                   for c in CATEGORIES)), None)
    if fixed is None:
        parser.error("未找到已完成的固定 selection 实验，可传 --fixed-run")
    print("对照来源：", fixed, flush=True)
    rows = []
    all_results = {"固定selection": [], "识别毫秒字符串": []}
    for cat in CATEGORIES:
        reader = IndexedCaseReader(str(inputs/cat), cat)
        scenario = {"name":cat, "alarm_type":cat, "data_dir":str(inputs/cat)}
        historic = read(fixed/"结果"/cat/"predictions.json")["results"]
        for name, total in all_results.items():
            results = []
            for number,start in enumerate((50,100,150),1):
                tag = f"round_{number:02d}"
                selection = read(fixed/"结果"/cat/tag/"实际selection.json")
                if name == "识别毫秒字符串":
                    selection["numeric_uptime_strings"] = True
                dest = out/name/cat/tag
                dest.mkdir(parents=True)
                train, test = list(range(start)), list(range(start,start+50))
                result = run_tree_once(scenario, reader.load_cases(train), reader.load_cases(test),
                                       train, test, selection, str(dest), "all", tag)
                results.extend(result["results"])
            if [r["case_idx"] for r in results] != list(range(50,200)):
                raise ValueError(f"测试窗口异常：{cat}")
            if name == "固定selection":
                fields = ("case_idx", "groundtruth", "rank", "pred_rc")
                if [[r[k] for k in fields] for r in results] != [[r[k] for k in fields] for r in historic]:
                    raise ValueError(f"{cat} 控制组与历史预测不一致，请核对树版本、输入、依赖")
            total.extend(results)
            rows.append(dict(category=cat, version=name, **calculate_metrics(results,0)))
    for name, total in all_results.items():
        rows.append(dict(category="四类等权平均",version=name,**calculate_metrics(total,0)))
    with (out/"summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, ["category","version","evaluated_count","top1","top3","top5","mrr"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(out/"summary.csv", flush=True)


if __name__ == "__main__":
    main()
