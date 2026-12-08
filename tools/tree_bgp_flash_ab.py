"""Compare aggregate BGP/port log features against the status-enhanced BGP tree."""
import argparse
import csv
from pathlib import Path

from tree_status_regression import IndexedCaseReader, calculate_metrics, data_files, new_run, read, run_tree_once, write_csv

CAT = "BGP邻接状态改变"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--status-run", type=Path, required=True)
    parser.add_argument("--ablation-run", type=Path)
    args = parser.parse_args()
    runs = args.root/"runs"
    prior = args.status_run
    audit = args.ablation_run or next((p for p in sorted(runs.glob("Tree_同selection_训练与测试数据消融_*"),reverse=True)
                                       if (p/"逐例错例.csv").is_file()), None)
    if not audit:
        parser.error("缺少首次分叉分析，可通过 --ablation-run 指定")
    import json
    with (audit/"逐例错例.csv").open(encoding="utf-8-sig") as f:
        focus = {r["csn"] for r in csv.DictReader(f) if r["category"] == CAT and
                 r["group"] == "人工对_Dataset错" and r["MM"] != r["MD"] and
                 json.loads(r["人工树首次分叉"]).get("feature") == "anomaly_logs-local_flash_count"}

    out = new_run(runs, "Tree_BGP_汇总闪断分组消融")
    print(out, flush=True)
    dataset = prior/"评测输入"/CAT
    manual = args.root/"data/manual"/CAT
    maps = [{i:csn for csn,(i,_) in data_files(p, "label").items()} for p in (dataset,manual)]
    if maps[0] != maps[1] or set(maps[0]) != set(range(200)):
        raise ValueError("人工和 Dataset 索引或 CSN 不一致")
    all_rows = {}
    metrics = []
    for version, folder, enabled in [("状态增强基线",dataset,False),("状态增强加汇总闪断",dataset,True),
                                     ("人工同selection",manual,False)]:
        reader = IndexedCaseReader(str(folder), CAT)
        records = []
        for n,start in enumerate((50,100,150),1):
            tag = f"round_{n:02d}"
            previous = prior/"结果"/CAT/"自动状态增强"/tag/"predictions.json"
            archived = read(previous)
            selection = dict(archived["selection"])
            if enabled:
                selection["summary_flash_families"] = True
            train, test = list(range(start)), list(range(start,start+50))
            dest = out/version/tag
            dest.mkdir(parents=True)
            report = run_tree_once(dict(name=CAT,alarm_type=CAT,data_dir=str(folder)), reader.load_cases(train),
                                   reader.load_cases(test),train,test,selection,str(dest),"all",tag)
            rows = report["results"]
            for old,r in zip(archived["results"],rows,strict=True):
                if old["case_idx"] != r["case_idx"] or old["groundtruth"] != r["groundtruth"]:
                    raise ValueError("配对窗口或真值不一致")
                if version == "状态增强基线" and old["pred_rc"] != r["pred_rc"]:
                    raise ValueError(f"基线无法复现：{r['case_idx']}")
            records.extend(rows)
        if [r["case_idx"] for r in records] != list(range(50,200)):
            raise ValueError("测试窗口不完整")
        all_rows[version] = records
        score = calculate_metrics(records,0)
        metrics.append(dict(version=version, n=score["evaluated_count"], hits=sum(r["rank"]==1 for r in records),
                            **{k:score[k] for k in ("top1","top3","top5","mrr")}))
    with (prior/"逐例变化.csv").open(encoding="utf-8-sig") as f:
        regressions = {r["csn"] for r in csv.DictReader(f) if r["category"] == CAT and
                       r["old_top1"] == r["truth"] != r["new_top1"]}
    details = []
    for b,new,m in zip(*all_rows.values(),strict=True):
        csn = maps[0][b["case_idx"]]
        details.append(dict(csn=csn, index=b["case_idx"],truth=b["groundtruth"],此前闪断分叉=csn in focus,
                            上轮退步=csn in regressions,基线排名=b["rank"],新版排名=new["rank"],人工排名=m["rank"],
                            基线首选=b["pred_top1_rc"],新版首选=new["pred_top1_rc"],人工首选=m["pred_top1_rc"]))
    write_csv(out/"逐例对照.csv",details)
    write_csv(out/"summary.csv",metrics)
    print(*metrics,sep="\n")
    for name, group in [("全部",details),("此前闪断分叉",[r for r in details if r["此前闪断分叉"]]),
                        ("上轮退步",[r for r in details if r["上轮退步"]])]:
        print(name,len(group),"条，旧错改对",sum(r["基线排名"]!=1 and r["新版排名"]==1 for r in group),
              "旧对变错",sum(r["基线排名"]==1 and r["新版排名"]!=1 for r in group))


if __name__ == "__main__":
    main()
