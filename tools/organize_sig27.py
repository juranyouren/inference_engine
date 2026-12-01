"""Plan or copy the server-side RCA workspace into SIG27 (Python 3.10+)."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

BASELINE = "rca_all_afbd18d_20261125_204347_xArxky"
REPO = "inference_engine-codex-tree-agent-fixed-split-eval"
EXPERIMENTS = ("rca_all_afbd18d_*", "rca_cause_desc_round1_*", "rca_round2_fields_*",
               "rca_offline_descriptions_*", "rca_offline_window_kpi_*", "rca_window_delivery_8cards_*")


def data_files(directory, kind):
    result = {}
    indices = set()
    for p in sorted(directory.glob(f"*_{kind}_*.json")):
        match = re.fullmatch(rf".+_(\d+)_{kind}_(\d+)\.json", p.name)
        if not match:
            raise ValueError(f"无法识别文件名 {p}")
        idx, csn = int(match[1]), match[2]
        if csn in result or idx in indices:
            raise ValueError(f"重复 CSN 或索引 {p}")
        result[csn] = (idx, p)
        indices.add(idx)
    if len(result) != 200:
        raise ValueError(f"{directory} 的 {kind} 仅找到 {len(result)} 条，预期 200")
    return result


def plan(home):
    units = home / "RCA_Units"
    sources = {"manual": (units, "label"), "raw": (units, "case"),
               "auto": (home / "anomalydetect_label_loss_ratio", "label")}
    scored = home / BASELINE / "inputs"
    if scored.is_dir():
        sources["evaluation"] = (scored, "label")
    categories = {p.name for p in units.iterdir() if p.is_dir() and
                  (any(p.glob("*_label_*.json")) or any(p.glob("*_case_*.json")))}
    if not categories:
        raise ValueError(f"没有找到类别：{units}")
    for name, (root, kind) in sources.items():
        found = {p.name for p in root.iterdir() if p.is_dir() and any(p.glob(f"*_{kind}_*.json"))}
        if found != categories:
            raise ValueError(f"{name} 的类别不一致：{found ^ categories}")
    rows = []
    for category in sorted(categories):
        maps = {name: data_files(root / category, kind) for name, (root, kind) in sources.items()}
        auto = maps["auto"]
        for name, records in maps.items():
            if records.keys() != auto.keys():
                raise ValueError(f"{category}/{name} CSN 不一致：{sorted(records.keys() ^ auto.keys())[:8]}")
        for idx, csn in enumerate(sorted(auto, key=lambda k: auto[k][0])):
            for name, records in maps.items():
                old, src = records[csn]
                kind = sources[name][1]
                dst = Path("data") / name / category / f"{category}_{idx}_{kind}_{csn}.json"
                rows.append((category, csn, name, idx, old, src, dst))
    return rows


def trees(home):
    repo = home / REPO
    if not (repo / "run_tree_agent_evaluation.py").is_file():
        raise ValueError(f"没有找到服务器项目代码：{repo}")
    yield repo, Path("code/inference_engine"), {"res", ".venv", "__pycache__", ".pytest_cache"}
    if (repo / "res").is_dir():
        yield repo/"res", Path("archive/repo-res"), set()
    extractor = home/"deploy/data_engine/anomalydetection"
    if extractor.is_dir():
        yield extractor, Path("code/anomalydetection"), {"__pycache__"}
    for p in sorted({p for pat in EXPERIMENTS for p in home.glob(pat) if p.is_dir()}):
        yield p, Path("archive/runs") / p.name, set()
    for name in ("RCA_Labels", "deploy/case_pool/anomalydetect_label_0", "deployment/case_pool/RCA_Units"):
        p = home / name
        if p.is_dir():
            yield p, Path("archive/datasets") / name, set()


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def put(src, dst, payload=None):
    expected = digest(src) if payload is None else hashlib.sha256(payload).hexdigest()
    if dst.is_symlink():
        raise ValueError(f"目标位置为符号链接：{dst}")
    if dst.exists():
        if digest(dst) != expected:
            raise ValueError(f"暂存副本与来源不一致，请检查：{dst}")
        return expected
    dst.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dst.parent, prefix=".copy-", delete=False) as f:
        tmp = Path(f.name)
    try:
        if payload is None:
            shutil.copy2(src, tmp)
        else:
            tmp.write_bytes(payload)
        if digest(tmp) != expected:
            raise ValueError(f"复制校验失败：{src}")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return expected


def indexed_payload(src, old, idx, csn):
    with src.open(encoding="utf-8-sig") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"预期 case/label JSON 对象：{src}")
    changed = False
    for key in ("case_idx", "input_index", "index", "idx", "case_id"):
        if key not in obj:
            continue
        v = obj[key]
        if key == "case_id" and (str(v) == csn or str(v) != str(old)):
            continue
        if str(v) not in {str(old), str(idx)}:
            raise ValueError(f"{src} 顶层 {key}={v!r} 与文件索引不符，需核对含义")
        new = str(idx) if isinstance(v, str) else idx
        if new != v:
            obj[key] = new
            changed = True
    if changed:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def copy_tree(src, dst, exclude, links):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name in exclude:
            continue
        d = dst/p.name
        if p.is_symlink():
            target = os.readlink(p)
            if not d.is_symlink():
                d.symlink_to(target)
            if os.readlink(d) != target:
                raise ValueError(f"符号链接目标不一致：{d}")
            links.append((str(p), target))
        elif p.is_dir():
            if d.is_symlink():
                raise ValueError(f"目录位置为符号链接：{d}")
            copy_tree(p, d, exclude, links)
        elif p.is_file():
            put(p, d)
        else:
            raise ValueError(f"不支持的特殊文件：{p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    home = args.home.resolve()
    dst = (args.dest or home/"SIG27").resolve()
    rows = plan(home)
    copies = list(trees(home))
    for src in [home/"RCA_Units", home/"anomalydetect_label_loss_ratio", *(p for p, _, _ in copies)]:
        if dst.is_relative_to(src.resolve()) or src.resolve().is_relative_to(dst):
            raise ValueError(f"目标目录与来源重叠：{src}")
    print(f"目标 {dst}；数据文件 {len(rows)} 份")
    for cat in sorted({r[0] for r in rows}):
        print(f"{cat}：200 个唯一 CSN，各来源一致，编号 0–199")
    for src, rel, _ in copies:
        print(f"{src} -> {rel}")
    for cat in sorted({r[0] for r in rows}):
        group = [r for r in rows if r[0] == cat]
        reference = {r[1] for r in group if r[2] == "auto" and r[3] < 50}
        for name in sorted({r[2] for r in group}):
            original = sorted((r for r in group if r[2] == name), key=lambda r: r[4])
            diff = reference ^ {r[1] for r in original[:50]}
            if diff:
                print(f"注意：{cat}/{name} 原前50与统一窗口有 {len(diff)} 个 CSN 集合差异；历史对比请按 CSN。")
    if not args.apply:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with (dst.parent/f".{dst.name}.import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dst.exists() and any(dst.iterdir()):
            raise ValueError(f"目标非空，已保留现有内容：{dst}")
        stage = dst.parent/f".{dst.name}.importing"
        stage.mkdir(exist_ok=True)
        links = []
        for src, rel, exclude in copies:
            print(f"复制并校验 {rel}", flush=True)
            copy_tree(src, stage/rel, exclude, links)
        with (stage/"index.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("category","csn","dataset","index","old_index","source","current","sha256"))
            for cat, csn, name, idx, old, src, rel in rows:
                sha = put(src, stage/rel, indexed_payload(src, old, idx, csn))
                writer.writerow((cat,csn,name,idx,old,src,rel,sha))
        (stage/"runs").mkdir(exist_ok=True)
        (stage/"legacy-symlinks.json").write_text(json.dumps(links, ensure_ascii=False, indent=2))
        # Reject stale indexed data left by an interrupted import with changed sources.
        if {p.relative_to(stage) for p in (stage/"data").rglob("*.json")} != {r[-1] for r in rows}:
            raise ValueError("暂存区数据清单与本次预检不一致")
        (stage/"README.md").write_text(
            "# SIG27 工作区\n\n"
            "开发使用 code/inference_engine；部署版提取代码如有复制则位于 code/anomalydetection。\n"
            "data/raw 和 data/manual 来自 RCA_Units；data/auto 为自动提取输入；如有 data/evaluation，"
            "它是已有人工真值的评测输入。类别内按原自动索引排序后编号 0–199。"
            "逐文件来源、CSN 及 SHA-256 见 index.csv。新实验输出写入 runs/。\n\n"
            "archive 保留历史布局和原索引。旧脚本、报告及符号链接可能引用旧绝对路径；"
            "历史结果按 CSN 对照。新运行显式传入本工作区的输入和输出路径。\n",
            encoding="utf-8")
        stage.rename(dst)
        print(f"完成：{dst}；旧数据、代码和结果仍在原位置。")


if __name__ == "__main__":
    main()
