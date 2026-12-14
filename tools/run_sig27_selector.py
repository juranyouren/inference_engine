"""Prepare three paired SIG27 inputs and run independent rolling LLM selections."""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.tree_snapshot import BANDWIDTH, BGP, INTERFACE, OFFLINE
from rule_inferencer.feature_schema import FLASH_EVENTS
from organize_sig27 import data_files
from run_uptime_dataset import read, save
from sig27_run_directory import new_run


def alarm_ratio(text):
    parts = re.split(r"现有值如下\s*[:：]", str(text), maxsplit=1)
    if len(parts) != 2 or not re.search(r"入方向带宽使用率\s*>\s*0\.80*\b", parts[0]):
        return None
    match = re.search(r"入方向带宽使用率\s*[=＝]\s*(\d+(?:\.\d+)?)\s*(%?)(?=\s*[,，;；。]|\s*$)", parts[1])
    if match:
        return float(match[1]) / (100 if match[2] else 1)
    return None


def seconds(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 1000 if number >= 1e12 else number


def window_peak(raw, alarm):
    center = seconds(alarm)
    if center is None:
        return None
    series = raw.get("kpi", {}).get("设备", {}).get("掉线监控丢包率", [])
    if isinstance(series, dict):
        series = [series]
    points = []
    for item in series:
        for stamp, value in item.get("v", {}).items():
            t = seconds(stamp)
            if t is not None and abs(t - center) <= 60:
                try:
                    v = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v) and 0 <= v <= 100:
                    points.append(v)
    peak = max(points, default=None)
    return None if peak is not None and 0 < peak <= 1 else peak


def enrich(cat, obj, source, peak):
    if cat in (BGP, INTERFACE):
        info = obj["semantic_labels"].setdefault("other_info", {})
        ref = source["semantic_labels"].get("other_info", {})
        echo = info.setdefault("command_echo_info", {})
        other = ref.get("command_echo_info", {})
        key = "BGP_protocol_status" if cat == BGP else "remote_interface_status"
        if key not in echo and key in other:
            echo[key] = other[key]
        if cat == INTERFACE and not echo.get("local_interface_status"):
            local = other.get("local_interface_status")
            if local in ("UP", "DOWN", "ERROR DOWN", "Administratively DOWN"):
                echo["local_interface_status"] = local
        if cat == BGP:
            device = info.get("device_info", {}).get("remote_device", {})
            state = ref.get("device_info", {}).get("remote_device", {}).get("resource_status")
            if not device.get("resource_status") and state:
                obj["sig27_evidence"]["remote_resource_status"] = state
    if cat == OFFLINE:
        obj["sig27_evidence"]["window_peak_pct"] = peak


def training_flash_keys(manual):
    keys = set()
    for index, path in manual.values():
        if index < 50:
            logs = read(path)["semantic_labels"].get("anomaly_logs") or {}
            flash = logs.get("local_flash")
            if isinstance(flash, dict):
                keys.update(flash)
    if not keys:
        raise ValueError("接口 DOWN 首轮训练输入缺少 local_flash 键名")
    return sorted(keys)


def rebuild_flash(label, raw, keys):
    local = (raw.get("log") or {}).get("local")
    lines = local.get("logContent") if isinstance(local, dict) else None
    counts = Counter()
    for row in lines if isinstance(lines, list) else []:
        brief = row.get("syslog_brief") if isinstance(row, dict) else None
        if isinstance(brief, str) and brief.strip():
            counts[brief.strip()] += 1
    if not counts:
        return False
    sem = label["semantic_labels"]
    if sem.get("anomaly_logs") is None:
        sem["anomaly_logs"] = {}
    sem["anomaly_logs"]["local_flash"] = {key: counts[key] for key in keys}
    return True


def prepare(root, out, categories):
    base = root/"runs/uptime_v5zzw_3q/inputs/tree"
    for cat in categories:
        scored, dataset, manual, raw, auto = [
            data_files(p/cat, kind) for p, kind in (
                (base, "label"), (root/"Dataset", "label"), (root/"data/manual", "label"),
                (root/"data/raw", "case"), (root/"data/auto", "label"))]
        identity = {csn: i for csn, (i, _) in scored.items()}
        if set(identity.values()) != set(range(200)) or any(
            {k: v[0] for k, v in files.items()} != identity for files in (dataset, manual, raw, auto)
        ):
            raise ValueError(f"{cat}: 索引或 CSN 不一致")
        flash_keys = training_flash_keys(manual) if cat == INTERFACE else []
        if cat == BGP:
            flash_keys = sorted(FLASH_EVENTS)
        count = 0
        for csn, (_, path) in scored.items():
            obj = read(path)
            original = read(dataset[csn][1])
            excluded = {"root_cause", "sop", "root_cause_candidates"}
            for left, right, skip in ((original, obj, excluded | {"semantic_labels"}),
                                      (original["semantic_labels"], obj["semantic_labels"], excluded)):
                if {k:v for k,v in left.items() if k not in skip} != {k:v for k,v in right.items() if k not in skip}:
                    raise ValueError(f"{cat}/{csn}: Dataset 与归档输入不一致")
            human = read(manual[csn][1])
            def truth(label):
                value = label.get("root_cause")
                return value.get("category") if isinstance(value, dict) else value
            if not truth(obj) or truth(obj) != truth(human):
                raise ValueError(f"{cat}/{csn}: 真值不一致")
            evidence = {}
            peak = None
            if cat in (BANDWIDTH, OFFLINE):
                data = read(raw[csn][1])["raw_data"]
                alarm = data.get("alarm_content") or {}
                if cat == BANDWIDTH:
                    evidence["alarm_ratio"] = alarm_ratio(alarm.get("moi"))
                    count += evidence["alarm_ratio"] is not None
                else:
                    peak = window_peak(data, alarm.get("firstoccurutc") or obj.get("alarm_time"))
                    count += peak is not None
            for name, label in (("Dataset", obj), ("RCA_Units", human)):
                label["sig27_evidence"] = dict(evidence)
                save(out/"inputs"/name/cat/path.name, label)
            enrich(cat, obj, read(auto[csn][1]), peak)
            if flash_keys:
                count += rebuild_flash(obj, read(raw[csn][1])["raw_data"], flash_keys)
            save(out/"inputs/Dataset新"/cat/path.name, obj)
        if cat in (BGP, INTERFACE, BANDWIDTH, OFFLINE):
            print(cat, "有效原始证据", count, "/200", flush=True)
            if not count:
                raise ValueError(f"{cat}: 原始证据未解析")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/SIG27"))
    args = parser.parse_args()
    root = args.root.resolve()
    cats = sorted(p.name for p in (root/"Dataset").iterdir() if p.is_dir())
    if len(cats) != 4:
        parser.error(f"预期四个场景，实际 {cats}")
    out = new_run(root/"runs", "Tree_三数据集_LLM自选_BGP闪断D2全量验收")
    print(out, flush=True)
    prepare(root, out, cats)
    entry = Path(__file__).resolve().parents[1]/"run_tree_agent_evaluation.py"

    def lane(item):
        i, cat = item
        cards = f"{2*i},{2*i+1}"
        rows = []
        for dataset in ("Dataset", "Dataset新", "RCA_Units"):
            dest = out/"results"/dataset/cat
            dest.mkdir(parents=True)
            cmd = [sys.executable, "-u", str(entry), "--mode", "tree", "--selection-source", "selector",
                   "--sig27-profile", "--import-top-level-sop", "--ascend-devices", cards,
                   "--dataset-root", str(out/"inputs"/dataset/cat), "--output-dir", str(dest)]
            if dataset == "Dataset新" and cat == BGP:
                cmd.append("--complete-bgp-flash")
            with (dest/"run.log").open("w") as log:
                subprocess.run(cmd, cwd=entry.parent, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES":cards, "VLLM_WORKER_MULTIPROC_METHOD":"spawn"})
            row, = [r for r in read(dest/"tree/evaluation.json")["metrics"] if r["category"] == cat]
            if row["evaluated_count"] != 150:
                raise ValueError(f"{dest}: 评测数异常")
            rows.append(dict(dataset=dataset, **row))
        return rows

    with ThreadPoolExecutor(4) as pool:
        rows = [row for group in pool.map(lane, enumerate(cats)) for row in group]
    for dataset in ("Dataset", "Dataset新", "RCA_Units"):
        subset = [r for r in rows if r["dataset"] == dataset]
        rows.append(dict(dataset=dataset, category="四类等权平均", evaluated_count=600,
                         failed_count=sum(r["failed_count"] for r in subset),
                         **{k:sum(r[k] for r in subset)/4 for k in ("top1","top3","top5","mrr")}))
    with (out/"summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, ["dataset","category","evaluated_count","failed_count","top1","top3","top5","mrr"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(out/"summary.csv", flush=True)
    measured = [r for r in rows if r["dataset"] == "Dataset新" and r["category"] in cats]
    hits = sum(round(r["top1"] * r["evaluated_count"]) for r in measured)
    print(f"Dataset新 全量 Top-1：{hits}/600 = {hits/600:.2%}；"
          f"80% 目标：{'达到' if hits >= 480 else '未达到'}", flush=True)


if __name__ == "__main__":
    main()
