"""Run the SIG27 RCA_Labels experiment with manual sys_running_time."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from sig27_run_directory import new_run

from organize_sig27 import BASELINE, data_files, indexed_payload
from replay_sig27 import SCORES, WEEKEND, measures, read

CATEGORIES = ("BGP邻接状态改变", "入方向带宽利用率过高", "接口状态DOWN", "网络设备掉线")
FIELD = "sys_running_time"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def make_dataset(source, root, run):
    dest = root / "Dataset"
    audit = []
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "Dataset"
        for cat in CATEGORIES:
            inputs = data_files(source / cat, "label")
            manual = data_files(root / "data/manual" / cat, "label")
            if inputs.keys() != manual.keys() or {i for i, _ in manual.values()} != set(range(200)):
                raise ValueError(f"CSN 或 SIG27 索引不一致：{cat}")
            for csn, (idx, human) in manual.items():
                old, path = inputs[csn]
                payload = indexed_payload(path, old, idx, csn)
                obj = json.loads(payload) if payload else read(path)
                info = read(human)["semantic_labels"].get("other_info", {}).get("command_echo_info", {})
                sem = obj["semantic_labels"]
                original = sem.get("other_info", {}).get("command_echo_info", {})
                before = [FIELD in original, original.get(FIELD)]
                if FIELD in info:
                    sem.setdefault("other_info", {}).setdefault("command_echo_info", {})[FIELD] = info[FIELD]
                else:
                    original.pop(FIELD, None)
                audit.append([cat, idx, csn, before, [FIELD in info, info.get(FIELD)]])
                save(stage / cat / human.name, obj)
        if dest.exists():
            old_files = {p.relative_to(dest) for p in dest.rglob("*.json")}
            new_files = {p.relative_to(stage) for p in stage.rglob("*.json")}
            if old_files != new_files or any((dest/p).read_bytes() != (stage/p).read_bytes() for p in new_files):
                raise ValueError(f"已有不同内容的数据集：{dest}")
        else:
            stage.rename(dest)
    save(run / "uptime_audit.json", audit)
    return dest


def attach_alarm_window(obj, ref, csn):
    """Copy the archived per-CSN window at its original object path."""
    def locations(node, path=()):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "alarm_window":
                    yield path, value
                else:
                    yield from locations(value, (*path, key))

    def normalized(value):
        raw = str(value).strip()
        try:
            number = Decimal(raw)
        except InvalidOperation:
            return raw
        if number.is_finite() and Decimal("1e9") <= number < Decimal("1e10"):
            return number * 1000  # Contemporary Unix timestamp in seconds.
        return number

    audit = {}
    times = set()
    for name, item in (("Dataset", obj), ("offline_coop", ref)):
        raw = [item.get("alarm_time"), item["semantic_labels"].get("alarm_time")]
        audit[name] = raw
        for value in raw:
            if value is not None and str(value).strip():
                times.add(normalized(value))
    if len(times) > 1:
        raise ValueError(f"{csn} 告警时间冲突（依次为顶层、语义标签）：{audit}")
    windows = list(locations(ref))
    if not windows:
        raise ValueError(f"{csn} 存档 offline_coop 输入缺少 alarm_window")
    for path, window in windows:
        target = obj
        for key in path:
            target = target.setdefault(key, {})
        if window is None or ("alarm_window" in target and target["alarm_window"] != window):
            raise ValueError(f"{csn} 窗口为空或冲突：{path}")
        target["alarm_window"] = window
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--offline-coop-only", action="store_true", help="仅运行设备掉线合作模式")
    args = parser.parse_args()
    root = args.root.resolve()
    source = args.labels or root / "archive/datasets/RCA_Labels"
    if not source.is_dir():
        parser.error(f"找不到 {source}，可用 --labels 指定 RCA_Labels 原目录")
    (root/"runs").mkdir(exist_ok=True)
    run = new_run(root/"runs", "uptime")
    print(run, flush=True)
    dataset = make_dataset(source, root, run)
    history = root/"archive/runs"
    base = history/BASELINE
    weekend = history/WEEKEND
    cfg = read(weekend/"config.json")
    repo = base/Path(cfg["REPO"]).relative_to(cfg["BASE"])
    r1 = history/Path(cfg["R1"]).name
    runtime = run/"runtime"
    runtime.mkdir()
    for name in ("worker.py", "field_notes.py"):
        shutil.copyfile(weekend/name, runtime/name)
    save(runtime/"config.json", {"REPO":str(repo), "R1":str(r1)})
    jobs = []
    window_audit = {}
    window_errors = []
    for cat in CATEGORIES:
        for mode in (("tree", "competition", "cooperation") if cat == CATEGORIES[-1] else ("tree",)):
            coop = mode == "cooperation"
            if args.offline_coop_only and not coop:
                continue
            refs = data_files((r1/"inputs/offline_coop" if coop else base/"inputs")/cat, "label")
            windows = [(50, 38), (88, 38), (126, 37), (163, 37)] if args.offline_coop_only else [(50, 150)]
            test_indices = {i for start, count in windows for i in range(start, start + count)}
            folder = run/"inputs"/mode/cat
            for csn, (idx, path) in data_files(dataset/cat, "label").items():
                obj = read(path)
                ref = read(refs[csn][1])
                if coop and idx in test_indices:
                    try:
                        window_audit[csn] = attach_alarm_window(obj, ref, csn)
                    except ValueError as exc:
                        window_errors.append(f"index={idx} {exc}")
                        continue
                # Reuse scoring labels and procedure/candidate configuration only.
                for level, target in [(ref, obj), (ref["semantic_labels"], obj["semantic_labels"])]:
                    for key in ("root_cause", "root_cause_candidates", "sop"):
                        target.pop(key, None)
                        if key in level:
                            target[key] = level[key]
                save(folder/path.name, obj)
            entry = runtime/"worker.py" if coop else repo/"run_tree_agent_evaluation.py"
            out = run/"results"/cat/mode
            for part, (start, count) in enumerate(windows):
                dest = out/f"part_{part}" if args.offline_coop_only else out
                cmd = [sys.executable, "-u", str(entry), "--dataset-root", str(folder),
                       "--output-dir", str(dest), "--mode", mode, "--train-count", str(start),
                       "--test-count", str(count)]
                cmd += (["--cooperation-template", str(repo/"llm_interfaces/semantic_labels_template.json")]
                        if coop else ["--import-top-level-sop"])
                jobs.append((cat, mode, dest, cmd, start, count))
    save(run/"window_audit.json", {"matched": window_audit, "errors": window_errors})
    if window_errors:
        raise SystemExit(f"{len(window_errors)} 条窗口校验失败，详见 {run}/window_audit.json\n"
                         + "\n".join(window_errors[:5]))
    print(f"设备掉线 cooperation 已匹配 {len(window_audit)} 条测试窗口", flush=True)
    if args.prepare_only:
        return

    def lane(pair_jobs):
        pair, tasks = pair_jobs
        rows = []
        for cat, mode, out, cmd, start, count in tasks:
            print(f"{out.name} 卡 {pair} 测试索引 {start}–{start+count-1}", flush=True)
            out.mkdir(parents=True)
            env = dict(os.environ, REPO=str(repo), R1=str(r1), BASE=str(base), CATEGORY=cat,
                       MODE=mode, JOB="offline_coop" if mode == "cooperation" else "",
                       USE_R1=str(int(mode == "cooperation")), ASCEND_RT_VISIBLE_DEVICES=pair,
                       VLLM_WORKER_MULTIPROC_METHOD="spawn", PYTHONDONTWRITEBYTECODE="1")
            with (out/"run.log").open("w") as log:
                rc = subprocess.run(cmd+["--ascend-devices",pair], cwd=repo, env=env,
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            report = out/mode/"evaluation.json"
            if report.is_file():
                data = read(report)
                for row in data["metrics"]:
                    if (row["category"] == cat and row["method"] == mode and
                        row["evaluated_count"] == row["selected_count"] == count and
                        row["failed_count"] < count and
                        data["splits"][cat]["test_indices"] == list(range(start, start+count))):
                        rows.append(row)
            print(cat, mode, "退出码", rc, report, flush=True)
        return rows

    pairs = ("0,1", "2,3", "4,5", "6,7")
    with ThreadPoolExecutor(4) as pool:
        rows = [r for group in pool.map(lane, [(p,jobs[i::4]) for i,p in enumerate(pairs)]) for r in group]
    if len(rows) != len(jobs):
        raise SystemExit(f"完整报告 {len(rows)}/{len(jobs)}，请查看各任务 run.log")
    if args.offline_coop_only:
        failures, *scores = measures(rows)
        rows = [dict(category=CATEGORIES[-1], method="cooperation", evaluated_count=150,
                     failed_count=failures, **dict(zip(SCORES, scores)))]
    fields = ["category","method","evaluated_count","failed_count","top1","top3","top5","mrr"]
    with (run/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)



if __name__ == "__main__":
    main()
