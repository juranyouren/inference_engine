"""Run both agent methods on the verified D2 cohort and join the tree report."""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_sig27_selector import prepare, read, save, data_files, new_run, BGP, OFFLINE, BANDWIDTH
from replay_sig27 import BASELINE, WEEKEND, SPECIAL, SCORES, checked, measures, sha
from run_uptime_dataset import attach_alarm_window

REPO = Path(__file__).resolve().parents[1]


def prepare_jobs(root, tree, run):
    with (tree/"summary.csv").open(encoding="utf-8-sig") as f:
        metrics = [r for r in csv.DictReader(f) if r["dataset"] == "Dataset新"
                   and r["category"] != "四类等权平均"]
    cats = sorted(r["category"] for r in metrics)
    if len(set(cats)) != 4 or len(cats) != 4 or any(
        int(r["evaluated_count"]) != 150 or int(r["failed_count"]) for r in metrics
    ) or sum(round(float(r["top1"])*150) for r in metrics) != 480:
        raise ValueError("请指定已验收的 D2 480/600 目录")
    prepare(root, run, cats)
    history = root/"archive/runs"
    base, weekend = history/BASELINE, history/WEEKEND
    cfg = read(weekend/"config.json")
    r1 = history/Path(cfg["R1"]).name
    repo = base/Path(cfg["REPO"]).relative_to(cfg["BASE"])
    runtime = run/"runtime"
    runtime.mkdir()
    for name in ("worker.py", "field_notes.py"):
        shutil.copyfile(weekend/name, runtime/name)
    save(runtime/"config.json", {"REPO":str(repo), "R1":str(r1)})
    manifest = {"tree_run":str(tree), "inputs":[], "jobs":[], "sources":{}}
    for p in (runtime/"worker.py", runtime/"field_notes.py", r1/"definitions.py",
              r1/"window_delivery.py", repo/"llm_interfaces/semantic_labels_template.json",
              REPO/"llm_interfaces/competition.py", REPO/"tools/run_sig27_selector.py"):
        manifest["sources"][str(p)] = sha(p)
    jobs = []
    for cat in cats:
        fresh = data_files(run/"inputs/Dataset新"/cat, "label")
        frozen = data_files(tree/"inputs/Dataset新"/cat, "label")
        order = sorted(fresh, key=lambda key: fresh[key][0])
        special = SPECIAL.get(cat, "")
        refs = data_files((r1/"inputs"/special if special else base/"inputs")/cat, "label")
        truth = {}
        for i, csn in enumerate(order):
            _, path = fresh[csn]
            obj = read(path)
            if frozen[csn][0] != i or obj != read(frozen[csn][1]):
                raise ValueError(f"D2 输入不一致 {cat}/{i}/{csn}")
            rc = obj["root_cause"]
            truth[csn] = rc["category"] if isinstance(rc, dict) else rc
            sem = obj["semantic_labels"]
            extra = obj["sig27_evidence"]
            if cat == BGP and extra.get("remote_resource_status"):
                device = sem.setdefault("other_info", {}).setdefault("device_info", {}).setdefault("remote_device", {})
                if not device.get("resource_status"):
                    device["resource_status"] = extra["remote_resource_status"]
            if cat in (OFFLINE, BANDWIDTH):
                key = "offline_loss_rate" if cat == OFFLINE else "traffic_in"
                metrics_map = sem.setdefault("anomaly_kpi", {})
                if metrics_map.get(key) is None:
                    metrics_map[key] = {}
                kpi = metrics_map[key]
                if cat == OFFLINE and extra.get("window_peak_pct") is not None:
                    kpi["alarm_window_peak_percent_60s_each_side"] = extra["window_peak_pct"]
                if cat == BANDWIDTH and extra.get("alarm_ratio") is not None:
                    kpi["alarm_utilization_ratio"] = extra["alarm_ratio"]
            if i >= 50 and cat == OFFLINE:
                attach_alarm_window(obj, read(refs[csn][1]), csn)
            save(run/"inputs/competition"/cat/path.name, obj)
            ref = read(refs[csn][1])
            if ref.get("root_cause_candidates"):
                obj["root_cause_candidates"] = ref["root_cause_candidates"]
            for level in (obj, sem):
                level.pop("sop", None)
            save(run/"inputs/cooperation"/cat/path.name, obj)
            manifest["inputs"].append([cat, i, csn, sha(path)])
        for mode in ("competition", "cooperation"):
            coop = mode == "cooperation"
            work = repo if coop else REPO
            entry = runtime/"worker.py" if coop else REPO/"run_tree_agent_evaluation.py"
            dest = run/"results"/cat/mode
            cmd = [sys.executable, "-u", str(entry), "--mode",mode,"--dataset-root",
                   str(run/"inputs"/mode/cat), "--output-dir",str(dest),
                   "--train-count","50","--test-count","150"]
            cmd += (["--cooperation-template",str(repo/"llm_interfaces/semantic_labels_template.json")]
                    if coop else ["--import-top-level-sop"])
            env = dict(CATEGORY=cat, MODE=mode, JOB=special if coop else "",
                       USE_R1=str(int(coop and bool(special))), REPO=str(work),
                       R1=str(r1), BASE=str(base), VLLM_WORKER_MULTIPROC_METHOD="spawn",
                       PYTHONDONTWRITEBYTECODE="1")
            manifest["jobs"].append(dict(command=cmd, env=env))
            jobs.append((cat, mode, dest, cmd, env, order, truth))
    save(run/"manifest.json", manifest)
    rows = [dict(category=r["category"],method="tree",evaluated_count=150,failed_count=0,
                 **{k:float(r[k]) for k in SCORES}) for r in metrics]
    return jobs, rows


def execute(job, pair):
    cat, mode, dest, cmd, env, order, truth = job
    dest.mkdir(parents=True)
    print("启动", cat, mode, pair, flush=True)
    with (dest/"run.log").open("w") as log:
        rc = subprocess.run(cmd+["--ascend-devices",pair], cwd=env["REPO"], stdout=log,
                            stderr=subprocess.STDOUT, env={**os.environ,**env,
                            "ASCEND_RT_VISIBLE_DEVICES":pair}).returncode
    row, actual = checked(dest/mode, cat, mode, list(range(50,200)), list(enumerate(order)))
    if actual != {key:truth[key] for key in order[50:]} or row["failed_count"] == 150:
        raise ValueError(f"真值不符或全部失败 {dest}")
    print("完成",cat,mode,"退出码",rc,"失败",row["failed_count"],flush=True)
    return row


def report(run, rows):
    methods = ("competition","cooperation","tree")
    tmp = run/"summary.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category","method","evaluated_count","failed_count",*SCORES])
        for r in sorted(rows,key=lambda x:(x["category"],methods.index(x["method"]))):
            writer.writerow([r["category"],r["method"],150,r["failed_count"],*[r[k] for k in SCORES]])
        for mode in methods:
            group = [r for r in rows if r["method"] == mode]
            if len(group) == 4:
                writer.writerow(["四类等权平均",mode,600,*measures(group)])
    tmp.replace(run/"summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--tree-run",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    tree = args.tree_run
    if not tree:
        job = Path((root/"runs/Tree_D2全量验收_最近启动.txt").read_text().strip())
        tree = Path((job/"driver.log").read_text().splitlines()[0])
    run = new_run(root/"runs","SIG27_D2_双Agent全量")
    print(run,flush=True)
    jobs, rows = prepare_jobs(root,tree.resolve(),run)
    print("已核验800条D2输入",flush=True)
    if args.prepare_only:
        return
    errors = []
    with ThreadPoolExecutor(4) as pool:
        for offset in (0,1):
            tasks = {pool.submit(execute,job,f"{2*i},{2*i+1}"):job[2]
                     for i,job in enumerate(jobs[offset::2])}
            for task in as_completed(tasks):
                try:
                    rows.append(task.result())
                except Exception as exc:
                    errors.append(f"{tasks[task]}: {exc}")
                    print(errors[-1],flush=True)
                report(run,rows)
    if errors:
        raise SystemExit("\n".join(errors))
    print("完成",run/"summary.csv")


if __name__ == "__main__":
    main()
