"""Build a derived Dataset and replay the two affected fixed-selection tree scenarios."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from tree_uptime_ab import (
    CATEGORIES, IndexedCaseReader, calculate_metrics, data_files, make_dataset,
    new_run, read, run_tree_once, save, telemetry,
)

FIELDS = {"接口状态DOWN": "remote_interface_status", "BGP邻接状态改变": "BGP_protocol_status"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def commands(label):
    return label["semantic_labels"].get("other_info", {}).get("command_echo_info", {})


def add(label, field, value):
    label["semantic_labels"].setdefault("other_info", {}).setdefault("command_echo_info", {})[field] = value


def prepare(dataset, auto, inputs, out):
    audit = []
    for cat in CATEGORIES:
        labels = data_files(dataset/cat, "label")
        target = out/"Dataset_自动状态增强"/cat
        target.mkdir(parents=True)
        if cat not in FIELDS:
            for _, path in labels.values():
                shutil.copyfile(path, target/path.name)
            continue
        field = FIELDS[cat]
        sources, scoring = [data_files(root/cat, "label") for root in (auto, inputs)]
        if labels.keys() != sources.keys() or labels.keys() != scoring.keys():
            raise ValueError(f"来源 CSN 不一致：{cat}")
        for csn, (idx, path) in labels.items():
            score_idx, score_path = scoring[csn]
            label, scored = read(path), read(score_path)
            if score_idx != idx or telemetry(scored) != telemetry(label):
                raise ValueError(f"基线输入证据不一致：{cat}/{csn}")
            source = commands(read(sources[csn][1]))
            if field in commands(label):
                action = "保留已有键"
            elif field not in source:
                action = "两侧缺键"
            else:
                value = source[field]
                add(label, field, value)
                add(scored, field, value)
                action = "补空值" if value in (None, "", {}) else "补有效值"
            if action.startswith("补"):
                save(target/path.name, label)
            else:
                shutil.copyfile(path, target/path.name)
            save(out/"评测输入"/cat/path.name, scored)
            audit.append(dict(category=cat,index=idx,csn=csn,field=field,action=action,
                              auto_value=json.dumps(source[field],ensure_ascii=False) if field in source else "【缺键】"))
    write_csv(out/"补字段审计.csv", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--fixed-run", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root/"Dataset").is_dir():
        parser.error("缺少原始 Dataset")
    fixed = args.fixed_run or next((p for p in sorted((root/"runs").glob("Dataset_tree_固定日志与8项KPI_*"),reverse=True)
                                    if all((p/"结果"/c/"predictions.json").is_file() for c in FIELDS)), None)
    if fixed is None:
        parser.error("未找到固定 selection 存档，可用 --fixed-run 指定")
    out = new_run(root/"runs", "Tree_固定selection_自动状态补全")
    print(out, "固定selection来源", fixed, sep="\n", flush=True)
    dataset = make_dataset(args.labels or root/"archive/datasets/RCA_Labels", root, out)
    inputs = root/"runs/uptime_v5zzw_3q/inputs/tree"
    prepare(dataset, root/"data/auto", inputs, out)
    summary, changes = [], []
    for cat in FIELDS:
        archived = read(fixed/"结果"/cat/"predictions.json")["results"]
        versions = []
        for name, data in [("原Dataset",inputs),("自动状态增强",out/"评测输入")]:
            reader = IndexedCaseReader(str(data/cat),cat)
            scenario = dict(name=cat,alarm_type=cat,data_dir=str(data/cat))
            rows = []
            for n,start in enumerate((50,100,150),1):
                tag = f"round_{n:02d}"
                cfg = read(fixed/"结果"/cat/tag/"实际selection.json")
                dest = out/"结果"/cat/name/tag
                dest.mkdir(parents=True)
                train, test = list(range(start)), list(range(start,start+50))
                report = run_tree_once(scenario, reader.load_cases(train),reader.load_cases(test),
                                       train,test,cfg,str(dest),"all",tag)
                rows.extend(report["results"])
            if [r["case_idx"] for r in rows] != list(range(50,200)):
                raise ValueError(f"{cat} 测试窗口异常")
            metrics = calculate_metrics(rows,0)
            if metrics["evaluated_count"] != 150:
                raise ValueError(f"{cat} 真值缺失")
            if name == "原Dataset":
                for key in ("case_idx","rank","pred_rc","groundtruth"):
                    if [r[key] for r in rows] != [r[key] for r in archived]:
                        raise ValueError(f"{cat} 控制组未复现：{key}")
            versions.append(rows)
            summary.append(dict(category=cat, version=name, n=150,
                                top1_hits=sum(r["rank"]==1 for r in rows),
                                **{k:metrics[k] for k in ("top1","top3","top5","mrr")}))
        for old, new in zip(*versions):
            truth = old["groundtruth"]
            if truth != new["groundtruth"]:
                raise ValueError("两版真值不一致")
            changes.append(dict(category=cat,index=old["case_idx"],csn=Path(old["label_file_path"]).stem.rsplit("_",1)[1],
                                truth=truth,old_top1=old["pred_top1_rc"],new_top1=new["pred_top1_rc"],
                                old_rank=old["rank"],new_rank=new["rank"]))
        print(cat, "旧错改对",sum(a["rank"]!=1 and b["rank"]==1 for a,b in zip(*versions)),
              "旧对变错",sum(a["rank"]==1 and b["rank"]!=1 for a,b in zip(*versions)),flush=True)
    write_csv(out/"summary.csv", summary)
    write_csv(out/"逐例变化.csv", changes)
    print(out/"summary.csv", flush=True)


if __name__ == "__main__":
    main()
