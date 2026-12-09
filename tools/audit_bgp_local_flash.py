"""Compare manual local_flash counters with raw local syslog brief counts."""
import argparse
import csv
import json
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

SCOPES = ("全部本端", "本端±5分", "本端±15分", "目标接口全时段", "目标接口±5分", "目标接口±15分")
FOCUS = {"1103187575", "1104962646", "1132174268", "1179758558"}
EVENTS = {"linkDown_active(l)", "linkDown_clear(l)", "PEER_STATE_CHG(l)"}
CN = timezone(timedelta(hours=8))


def clock(value):
    s = str(value).strip()
    if re.fullmatch(r"\d{13}", s):
        return int(s)
    if re.fullmatch(r"\d{10}(?:\.\d+)?", s):
        return int(Decimal(s) * 1000)
    if re.match(r"^20\d\d[-/]\d\d[-/]\d\d[T ]", s):
        try:
            t = datetime.fromisoformat(s.replace("/", "-").replace("Z", "+00:00"))
            return round((t if t.tzinfo else t.replace(tzinfo=CN)).timestamp() * 1000)
        except ValueError:
            pass
    return None


def port(value):
    return re.sub(r"\s+", "", str(value or "")).casefold()


def index(root, kind):
    paths = {}
    for p in root.glob(f"*_{kind}_*.json"):
        csn = p.stem.rsplit("_", 1)[-1]
        if csn in paths:
            raise ValueError(f"重复 {kind} CSN {csn}")
        paths[csn] = p
    return paths


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collect(raw, flash, logs):
    alarm = clock((raw.get("alarm_content") or {}).get("firstoccurutc"))
    topo = raw.get("topo")
    targets = set()
    if isinstance(topo, dict) and len(topo) == 1:
        key, links = next(iter(topo.items()))
        targets.add(port(key))
        for link in links if isinstance(links, list) else [links]:
            if isinstance(link, dict):
                targets.add(port(link.get("local_ifname")))
        targets.discard("")
    counts = defaultdict(Counter)
    for rec in logs:
        if not isinstance(rec, dict):
            continue
        event = rec.get("syslog_brief")
        if not isinstance(event, str) or event.strip() not in flash:
            continue
        c = counts[event.strip()]
        t = clock(rec.get("timestamp"))
        if t is None:
            t = clock(rec.get("syslog_timestamp"))
        names = {port(v) for v in re.findall(
            r"(?:^|[(,;\s])(?:LocalIfName|ifName)\s*=\s*([^,;)]+)",
            str(rec.get("syslog_message") or ""), re.I)} - {"", "-"}
        matched = bool(names & targets)
        c["行内无接口名"] += not names
        c["无事件时间"] += t is None
        c["全部本端"] += 1
        c["目标接口全时段"] += matched
        for minutes in (5, 15):
            if t is not None and alarm is not None and abs(t - alarm) <= minutes * 60000:
                c[f"本端±{minutes}分"] += 1
                c[f"目标接口±{minutes}分"] += matched
    return counts, targets, alarm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/sbp/RCA_Units/BGP邻接状态改变"))
    parser.add_argument("--runs", type=Path, default=Path("/home/sbp/SIG27/runs"))
    parser.add_argument("--expected", type=int, default=200)
    args = parser.parse_args()
    cases, labels = index(args.root, "case"), index(args.root, "label")
    if len(cases) != args.expected or cases.keys() - labels.keys():
        parser.error(f"case={len(cases)}，期望={args.expected}，缺 label={len(cases.keys()-labels.keys())}")
    rows, quality = [], Counter()
    for csn, path in sorted(cases.items()):
        raw = load(path)["raw_data"]
        label = load(labels[csn])
        flash = (label.get("semantic_labels") or {}).get("anomaly_logs") or {}
        flash = flash.get("local_flash")
        if not isinstance(flash, dict) or not flash:
            quality["人工local_flash缺失或空"] += 1
            continue
        local = (raw.get("log") or {}).get("local") or {}
        logs = local.get("logContent")
        if not isinstance(logs, list):
            quality["原始本端logContent缺失"] += 1
            continue
        counts, targets, alarm = collect(raw, flash, logs)
        for event, value in flash.items():
            if not re.fullmatch(r"\d+", str(value)):
                quality["非整型人工计数项"] += 1
                continue
            row = dict(csn=csn, truth=(label.get("root_cause") or {}).get("category", ""),
                       event=event, manual=int(value))
            for scope in SCOPES:
                missing = (scope.startswith("目标") and not targets) or ("±" in scope and alarm is None)
                row[scope] = None if missing else counts[event][scope]
            for key in ("行内无接口名", "无事件时间"):
                row[key] = counts[event][key]
            rows.append(row)
    if not rows:
        parser.error("无可比较计数项")
    args.runs.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=args.runs, prefix=datetime.now(CN).strftime("BGP_人工闪断计数口径核验_%Y%m%d_%H%M%S_")))
    with (out / "逐例逐事件.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    lines = [f"覆盖 case {len({r['csn'] for r in rows})}，质量记录 {dict(quality)}",
             "人工正计数项：精确相等数 / 可比较项；平均绝对误差"]
    for scope in SCOPES:
        errors = [abs(r["manual"] - r[scope]) for r in rows if r["manual"] > 0 and r[scope] is not None]
        mae = f"{sum(errors)/len(errors):.3f}" if errors else "NA"
        lines.append(f"{scope} {errors.count(0)}/{len(errors)} MAE={mae}")
    cols = ("csn", "event", "manual", *SCOPES, "行内无接口名")
    lines.append(" | ".join(cols))
    for r in rows:
        if r["csn"] in FOCUS and r["event"] in EVENTS:
            lines.append(" | ".join(str(r[k]) for k in cols))
    lines.append(f"输出目录 {out}")
    report = "\n".join(lines)
    (out / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
