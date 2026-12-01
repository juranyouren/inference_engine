"""Reproduce the archived 2026-11-30 automatic-input benchmark inside SIG27."""
import argparse
import csv
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

from organize_sig27 import BASELINE, data_files, indexed_payload

SNAPSHOT = Path(__file__).resolve().parents[1]/"benchmarks/2026-11-30/自动提取.csv"
WEEKEND = "rca_round2_fields_20261127_191309_ZmewYF"
SCORES = ("top1", "top3", "top5", "mrr")
SPECIAL = {"BGP邻接状态改变": "bgp_coop", "网络设备掉线": "offline_coop"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def measures(parts):
    n = sum(r["evaluated_count"] for r in parts)
    return [sum(r["failed_count"] for r in parts),
            *(sum(r[k]*r["evaluated_count"] for r in parts)/n for k in SCORES)]


def checked(folder, cat, mode, indices, files):
    report = read(folder/"evaluation.json")
    if report["mode"] != mode or report["splits"][cat]["test_indices"] != indices:
        raise ValueError(f"测试窗口不符：{folder}")
    row, = [r for r in report["metrics"] if r["category"] == cat and r["method"] == mode]
    expected = {key for i, key in files if i in indices}
    traces = list((folder/"traces").rglob("result.json"))
    if not (len(traces) == len(expected) == len(indices) == row["evaluated_count"] == row["selected_count"]):
        raise ValueError(f"结果数量不符：{folder}")
    observed = {}
    failed = 0
    for p in traces:
        item = read(p)
        key = re.search(r"_label_(\d+)\.json$", item["label_file_path"])[1]
        observed[key] = item["groundtruth"]
        failed += bool(item.get("error") or item.get("status") == "failed")
    if set(observed) != expected or not all(observed.values()) or failed != row["failed_count"]:
        raise ValueError(f"CSN、真值或失败数不符：{folder}")
    return row, observed


def reference(folders, cat, mode, indices, files):
    for folder in folders:
        try:
            row, truth = checked(folder, cat, mode, indices, files)
            return folder, row, truth
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"{cat}/{mode} 找不到与测试样本匹配的存档报告：{folders}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, run):
    history = root/"archive/runs"
    base, weekend = history/BASELINE, history/WEEKEND
    cfg = read(weekend/"config.json")
    r1 = history/Path(cfg["R1"]).name
    old_repo = Path(cfg["REPO"])
    repo = base/old_repo.relative_to(cfg["BASE"])
    entry = repo/"run_tree_agent_evaluation.py"
    wrapper = run/"runtime"
    wrapper.mkdir()
    for name in ("worker.py", "field_notes.py"):
        shutil.copyfile(weekend/name, wrapper/name)
    (wrapper/"config.json").write_text(json.dumps({"REPO":str(repo), "R1":str(r1)}))
    scripts = [entry, repo/"llm_interfaces/semantic_labels_template.json",
               r1/"run_job.py", r1/"definitions.py", r1/"window_delivery.py",
               wrapper/"worker.py", wrapper/"field_notes.py"]
    provenance = {"sources_sha256":{str(p):sha(p) for p in scripts}, "groups":[]}
    with (root/"index.csv").open(encoding="utf-8-sig") as f:
        index = {(r["category"], r["csn"]):int(r["index"]) for r in csv.DictReader(f)
                 if r["dataset"] == "evaluation"}
    with SNAPSHOT.open(encoding="utf-8-sig") as f:
        archived = [r for r in csv.DictReader(f) if "平均" not in r["告警类别"]]
    jobs = []
    for table in archived:
        cat, mode = table["告警类别"], table["方法"]
        coop = mode == "cooperation"
        special = SPECIAL.get(cat, "") if coop else ""
        source = r1/"inputs"/special/cat if special else base/"inputs"/cat
        records = data_files(source, "label")
        data = run/"inputs"/mode/cat
        data.mkdir(parents=True)
        order = sorted(records, key=lambda k: records[k][0])
        truth = {}
        for n, key in enumerate(order):
            if index.get((cat,key)) != n:
                raise ValueError(f"SIG27 索引与历史排序不一致：{cat}/{key}")
            old, p = records[key]
            payload = indexed_payload(p, old, n, key)
            target = data/f"{cat}_{n}_label_{key}.json"
            if payload is None:
                shutil.copyfile(p, target)
            else:
                target.write_bytes(payload)
            label = read(target)
            gt = (label.get("semantic_labels") or {}).get("root_cause") or label.get("root_cause")
            truth[key] = gt.get("category") if isinstance(gt, dict) else gt
        windows = [(50,38),(88,38),(126,37),(163,37)] if special=="offline_coop" else [(50,150)]
        refs = []
        historic = list(zip([records[k][0] for k in order], order))
        for i,(skip,n) in enumerate(windows):
            indices = list(range(skip, skip+n))
            folders = ([base/"results"/cat/mode] if not coop else
                       [p/mode for p in sorted((weekend/"results"/cat/mode/f"part_{i}").glob("attempt_*"),reverse=True)])
            folder, row, answers = reference(folders, cat, mode, [historic[x][0] for x in indices], historic)
            if any(truth[k] != gt for k,gt in answers.items()):
                raise ValueError(f"输入与历史报告真值不符：{folder}")
            refs.append(row)
            dest = run/"results"/cat/mode/f"part_{i}"
            cmd = [sys.executable,"-u",str(wrapper/"worker.py" if coop else entry),
                   "--dataset-root",str(data),"--output-dir",str(dest),"--mode",mode,
                   "--train-count",str(skip),"--test-count",str(n)]
            cmd += ["--cooperation-template",str(scripts[1])] if coop else ["--import-top-level-sop"]
            env = {"CATEGORY":cat,"MODE":mode,"JOB":special,"USE_R1":str(int(bool(special))),
                   "REPO":str(repo),"R1":str(r1),"BASE":str(base),"PYTHONDONTWRITEBYTECODE":"1",
                   "VLLM_WORKER_MULTIPROC_METHOD":"spawn"}
            jobs.append((cat,mode,dest,cmd,env,repo,indices,order,answers,row))
            provenance["groups"].append({"category":cat,"mode":mode,"part":i,"source":str(source),
                "report":str(folder),"test_csn":order[skip:skip+n],"command":cmd,"env":env})
        for val,k in zip(measures(refs)[1:],("Top-1","Top-3","Top-5","MRR")):
            if abs(100*val-float(table[k].rstrip("%"))) > .005001:
                raise ValueError(f"{cat}/{mode}/{k} 与冻结表不符")
    (run/"manifest.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--pairs",default="0,1;2,3;4,5;6,7",help="分号分隔的双卡组")
    args = parser.parse_args()
    pairs = args.pairs.split(";")
    cards = args.pairs.replace(";",",").split(",")
    if not all(re.fullmatch(r"\d+,\d+",x) for x in pairs) or len(set(map(int,cards))) != len(cards):
        parser.error("每组需要两张独占卡，例如 --pairs '0,1;2,3'")
    root = args.root.resolve()
    if not (root/"index.csv").is_file():
        parser.error(f"{root} 缺少 SIG27/index.csv，请检查迁移或 --root")
    runs = root/"runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="replay_20261130_",dir=runs))
    print(f"结果目录：{run}",flush=True)
    jobs = prepare(root,run)
    print(f"通过：{len(jobs)} 个任务的存档指标、测试 CSN 和真值。",flush=True)
    if args.check_only:
        return
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    rows, errors = [], []
    lock = threading.Lock()

    def lane(pair):
        while True:
            try:
                cat,mode,dest,cmd,env,repo,indices,order,answers,ref = pending.get_nowait()
            except queue.Empty:
                return
            try:
                dest.mkdir(parents=True)
                with (dest/"run.log").open("w") as log:
                    rc = subprocess.run(cmd+["--ascend-devices",pair],cwd=repo,stdout=log,
                        stderr=subprocess.STDOUT,env={**os.environ,**env,"ASCEND_RT_VISIBLE_DEVICES":pair}).returncode
                row, actual = checked(dest/mode,cat,mode,indices,list(enumerate(order)))
                if actual != answers:
                    raise ValueError("复跑真值不一致")
                with lock:
                    rows.append((cat,mode,ref,row))
                print(f"完成 {dest.relative_to(run)}，退出码 {rc}，失败 {row['failed_count']}",flush=True)
            except Exception as exc:
                with lock:
                    errors.append(f"{dest}: {exc}")

    with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        list(pool.map(lane,pairs))
    with (run/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["类别","模式","口径","评测数","失败数",*SCORES])
        for cat,mode in sorted({r[:2] for r in rows}):
            group = [r for r in rows if r[:2]==(cat,mode)]
            n = sum(r[3]["evaluated_count"] for r in group)
            if n != 150:
                continue
            before, after = (measures([r[i] for r in group]) for i in (2,3))
            for label,vals in [("存档",before),("复跑",after),("差值", [b-a for a,b in zip(before,after)])]:
                writer.writerow([cat,mode,label,n,*vals])
        for mode in ("competition","cooperation"):
            group = [r for r in rows if r[1] == mode]
            n = sum(r[3]["evaluated_count"] for r in group)
            if n == 600:
                before, after = (measures([r[i] for r in group]) for i in (2,3))
                for label, vals in [("存档",before),("复跑",after),("差值",[b-a for a,b in zip(before,after)])]:
                    writer.writerow(["四类等权平均",mode,label,n,*vals])
    if errors:
        raise SystemExit("\n".join(errors))
    print(run/"comparison.csv")


if __name__ == "__main__":
    main()
