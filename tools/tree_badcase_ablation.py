"""Cross manual/Dataset training and test evidence with archived round selections."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.common import IndexedCaseReader
from inference.tree import extract_features_for_cases, train_tree_model
from rule_inferencer.feature_schema import KPI_FIELDS
from organize_sig27 import data_files
from replay_sig27 import read
from run_uptime_dataset import CATEGORIES
from sig27_run_directory import new_run


def write(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def divergence(model, names, a, b):
    # sklearn applies its split thresholds to float32 feature vectors.
    import numpy as np
    tree = model.tree_
    node = 0
    while tree.children_left[node] != tree.children_right[node]:
        col = tree.feature[node]
        threshold = tree.threshold[node]
        left_a = np.float32(a[col]) <= threshold
        left_b = np.float32(b[col]) <= threshold
        if left_a != left_b:
            return dict(feature=names[col], threshold=float(threshold),
                        manual_value=float(a[col]), dataset_value=float(b[col]))
        node = tree.children_left[node] if left_a else tree.children_right[node]
    return {}


def evidence(case, feature):
    sem = case["semantic_labels"]
    group, _, name = feature.partition("-")
    data = sem.get(group)
    if not isinstance(data, dict):
        return {group: data} if group in sem else {}
    if group == "anomaly_kpi":
        metric = name.split("-", 1)[0]
        return {"alarm_time": case.get("alarm_time"), group: {
            k: data[k] for k in KPI_FIELDS.get(metric, (metric,)) if k in data}}
    if group == "anomaly_logs":
        section, sep, event = name.partition(":")
        if sep and isinstance(data.get(section), dict):
            return {section: {event: data[section][event]} if event in data[section] else {}}
        section = name.split("-", 1)[0].removesuffix("_count")
        if section == "syslog_brief_flash":
            section = "syslog_brief"
        return {section: data[section]} if section in data else {}
    if group == "other_info":
        section = name.split("-", 1)[0]
        return {"alarm_time": case.get("alarm_time"), section: data.get(section)}
    return {group: data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--paired-run", type=Path)
    args = parser.parse_args()
    runs = args.root/"runs"
    paired = args.paired_run or next((p for p in sorted(runs.glob("paired_tree_*"),
        key=lambda p:p.stat().st_mtime, reverse=True) if (p/"summary.csv").is_file()), None)
    if paired is None:
        parser.error("缺少已完成的 paired_tree 实验，请指定 --paired-run")
    out = new_run(runs, "Tree_同selection_训练与测试数据消融")
    print(out, paired, sep="\n", flush=True)
    details, summary, counts = [], [], Counter()
    for cat in CATEGORIES:
        folders = [paired/version/cat/"tree" for version in ("manual","Dataset")]
        reports = [read(p/"evaluation.json") for p in folders]
        inputs = [Path(r["dataset_root"]) for r in reports]
        ids = [{idx:csn for csn,(idx,_) in data_files(p,"label").items()} for p in inputs]
        if ids[0] != ids[1] or set(ids[0]) != set(range(200)):
            raise ValueError(f"{cat} 的 CSN 或索引不一致")
        cases = [IndexedCaseReader(str(p),cat).load_cases(range(200)) for p in inputs]
        if any(a["root_cause"] != b["root_cause"] for a,b in zip(*cases)):
            raise ValueError(f"{cat} 的两套输入真值不一致")
        archived = [{r["case_idx"]:r for r in read(p/cat/"predictions.json")["results"]} for p in folders]
        hits = Counter()
        for number,start in enumerate((50,100,150),1):
            selections = [read(p/cat/f"round_{number:02d}"/"selection.json") for p in folders]
            if selections[0] != selections[1]:
                raise ValueError(f"{cat} 第 {number} 轮 selection 不同")
            sel = selections[0]
            matrices = [extract_features_for_cases(c[start:start+50],sel) for c in cases]
            models = [train_tree_model(c[:start],sel) for c in cases]
            preds = {}
            for i,(model,names,encoder) in enumerate(models):
                for j,(columns,x,_) in enumerate(matrices):
                    if names != columns:
                        raise ValueError("特征列不一致")
                    preds[i,j] = encoder.inverse_transform(model.predict(x)).tolist()
            for pos in range(50):
                idx = start+pos
                gt = cases[0][idx]["root_cause"]
                cells = {k:v[pos] for k,v in preds.items()}
                for side in (0,1):
                    old = archived[side][idx]
                    if old["groundtruth"] != gt or old["pred_top1_rc"] != cells[side,side]:
                        raise ValueError(f"{cat}/{idx} 控制组预测无法复现")
                for key,pred in cells.items():
                    hits[key] += pred == gt
                if cells[0,0] == cells[1,1] == gt:
                    continue
                group = ("人工对_Dataset错" if cells[0,0]==gt else
                         "人工错_Dataset对" if cells[1,1]==gt else "两侧均错")
                item = dict(category=cat, round=number, index=idx, csn=ids[0][idx], truth=gt, group=group,
                            manual_label=cases[0][idx]["_label_file_path"],
                            dataset_label=cases[1][idx]["_label_file_path"])
                for key,tag in [((0,0),"MM"),((0,1),"MD"),((1,0),"DM"),((1,1),"DD")]:
                    item[tag] = cells[key]
                for side,tag in [(0,"人工树"),(1,"Dataset树")]:
                    model,names,_ = models[side]
                    diff = divergence(model,names,matrices[0][1][pos],matrices[1][1][pos])
                    if diff and group == "人工对_Dataset错" and cells[side,0] != cells[side,1]:
                        path = out/"证据"/cat/f"{idx}_{ids[0][idx]}_{tag}.json"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps({**diff, "truth":gt, "manual":evidence(cases[0][idx],diff["feature"]),
                            "Dataset":evidence(cases[1][idx],diff["feature"])}, ensure_ascii=False,indent=2),encoding="utf-8")
                    item[tag+"首次分叉"] = json.dumps(diff,ensure_ascii=False)
                    if diff and cells[side,0] != cells[side,1]:
                        counts[cat,group,tag,diff["feature"]] += 1
                details.append(item)
        summary.append(dict(category=cat,MM=hits[0,0],MD=hits[0,1],DM=hits[1,0],DD=hits[1,1]))
    write(out/"四组Top1命中.csv",summary,["category","MM","MD","DM","DD"])
    write(out/"逐例错例.csv",details,["category","round","index","csn","truth","group","manual_label",
          "dataset_label","MM","MD","DM","DD","人工树首次分叉","Dataset树首次分叉"])
    with (out/"改变首选的首次分叉.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["场景","正误分组","固定的树","首次分叉特征","条数"])
        w.writerows([*k,n] for k,n in counts.most_common())
    for row in summary:
        print(row)
    print("人工对_Dataset错，按人工树更换测试输入后首选发生变化的首次分叉：")
    print([(k[0],k[3],v) for k,v in counts.most_common() if k[1:3]==("人工对_Dataset错","人工树")][:12])


if __name__ == "__main__":
    main()
