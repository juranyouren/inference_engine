"""Windows/company API launcher; optionally consume the approved DatasetNew ZIP."""
import argparse
import re
import shutil
import tempfile
import zipfile
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

import run_tree_agent_evaluation as evaluator

CATEGORIES = ("BGP邻接状态改变", "入方向带宽利用率过高", "接口状态DOWN", "网络设备掉线")
SMOKE_CATEGORY = "接口状态DOWN"


def index_of(category, name):
    match = re.fullmatch(rf"(?:{re.escape(category)}_)?(\d+)_label_(\d+)\.json", name)
    if match:
        return int(match[1]), match[2]
    return None


def copy_inputs(zpath, dest, categories, required):
    by_category = {cat: {} for cat in categories}
    csns = {cat: set() for cat in categories}
    with zipfile.ZipFile(zpath) as z:
        for member in z.infolist():
            if member.is_dir() or "\\" in member.filename:
                continue
            parts = PurePosixPath(member.filename).parts
            if len(parts) != 3 or parts[0] not in ("DatasetNew", "Dataset新") or parts[1] not in categories:
                continue
            _, cat, name = parts
            parsed = index_of(cat, name)
            if not parsed:
                continue
            idx, csn = parsed
            if idx >= required:
                continue
            if idx in by_category[cat] or csn in csns[cat]:
                raise ValueError(f"{cat}: duplicate sample index or CSN")
            by_category[cat][idx] = (name, member)
            csns[cat].add(csn)
        for cat, by_index in by_category.items():
            if set(by_index) != set(range(required)):
                raise ValueError(f"{cat}: expected inputs 0–{required - 1}")
            folder = dest / cat
            folder.mkdir(parents=True)
            for name, member in by_index.values():
                with z.open(member) as src, (folder / name).open("xb") as out:
                    shutil.copyfileobj(src, out)


def check_directory(root, categories, required):
    for cat in categories:
        folder = root / cat
        if not folder.is_dir():
            raise ValueError(f"Missing DatasetNew category: {cat}")
        indices, csns = set(), set()
        for file in folder.glob("*_label_*.json"):
            parsed = index_of(cat, file.name)
            if not parsed or not file.is_file():
                raise ValueError(f"{cat}: invalid label filename")
            idx, csn = parsed
            if idx in indices or csn in csns:
                raise ValueError(f"{cat}: duplicate sample index or CSN")
            indices.add(idx)
            csns.add(csn)
        if not set(range(required)) <= indices or (required == 200 and len(indices) != 200):
            raise ValueError(f"{cat}: expected inputs 0–{required - 1}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--dataset-root", type=Path)
    grp.add_argument("--dataset-zip", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--opencode-config", type=Path,
                   default=Path.home()/".config"/"opencode"/"opencode.jsonc")
    p.add_argument("--provider", default="myllm")
    p.add_argument("--model", default="maas-glm-5.1-zhipu")
    p.add_argument("--allow-private-http", action="store_true")
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    out = a.output or here/"runs"/(
        ("SIG27_公司API_单条_" if a.smoke else "SIG27_公司API_全量_")
        + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
    if out.exists():
        p.error("Output directory already exists; use a new one.")
    categories = (SMOKE_CATEGORY,) if a.smoke else CATEGORIES
    required = 51 if a.smoke else 200
    with tempfile.TemporaryDirectory(prefix="sig27_data_") if a.dataset_zip else nullcontext(None) as tmp:
        try:
            root = Path(tmp) if tmp else (a.dataset_root or here/"DatasetNew")
            if tmp:
                copy_inputs(a.dataset_zip, root, categories, required)
            check_directory(root, categories, required)
            if not a.smoke and {x.name for x in root.iterdir() if x.is_dir()} != set(CATEGORIES):
                p.error("DatasetNew must contain exactly the four accepted categories.")
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            p.error(f"Dataset validation failed: {type(exc).__name__}: {exc}")
        args = [
            "--dataset-root", str(root/SMOKE_CATEGORY if a.smoke else root),
            "--output-dir", str(out), "--mode", "tree", "--selection-source", "selector",
            "--selector-backend", "company-api", "--sig27-profile", "--import-top-level-sop",
            "--train-count", "50", "--test-count", "1" if a.smoke else "150",
            "--tree-block-size", "50", "--opencode-config", str(a.opencode_config),
            "--provider", a.provider, "--company-model", a.model,
        ]
        if a.allow_private_http:
            args += ["--allow-private-http"]
        print(f"RESULT_DIR: {out.resolve()}", flush=True)
        settings = evaluator.build_arg_parser().parse_args(args)
        try:
            report = evaluator.run(settings)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            p.error(str(exc))
        row, = [r for r in report["metrics_by_mode"]["tree"] if r["category"] == "ALL"]
        expected = 1 if a.smoke else 600
        print(f"EVALUATED: {row['evaluated_count']}/{expected}; FAILED: {row['failed_count']}")
        return int(row["evaluated_count"] != expected or row["failed_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())

