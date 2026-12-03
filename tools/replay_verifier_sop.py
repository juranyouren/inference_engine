"""Replay saved SIG27 competition verifier prompts with the case SOP appended."""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from organize_sig27 import BASELINE, data_files
from replay_sig27 import read
from run_uptime_dataset import CATEGORIES
from sig27_run_directory import new_run


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def worker(root, run, cat, model_len):
    import config
    from llm_interfaces.agent_runner import complete_ranking, response_json
    from llm_interfaces.data_adapter import read_sop, with_top_level_sop
    from llm_interfaces.result_parser import prediction_fields
    from llm_interfaces.llm_engine import LLMEngine
    from vllm import SamplingParams

    offline = cat == CATEGORIES[-1]
    source = root/"runs/uptime_v5zzw_3q" if offline else root/"archive/runs"/BASELINE
    inputs = source/"inputs/competition"/cat if offline else source/"inputs"/cat
    labels = data_files(inputs, "label")
    reports = source/"results"/cat/"competition"
    if offline:
        reports = reports/"competition"
    report = read(reports/"evaluation.json")
    expected = report["splits"][cat]["test_indices"]
    traces = {}
    for path in (reports/"traces").rglob("result.json"):
        row = read(path)
        idx = row["case_idx"]
        if idx in traces:
            raise ValueError(f"重复 trace：{path}")
        traces[idx] = (path, row)
    if len(expected) != 150 or set(expected) != set(traces):
        raise ValueError(f"{cat} trace 与存档窗口不一致")
    dest = run/cat
    model = LLMEngine.get_instance(model_path=config.MODEL_PATH, max_model_len=model_len).llm
    params = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=4096)
    rows = []
    for idx in expected:
        path, old = traces[idx]
        csn = Path(old["label_file_path"]).stem.rsplit("_",1)[1]
        label_idx, label = labels[csn]
        if idx != label_idx or not old.get("groundtruth"):
            raise ValueError(f"索引或真值异常：{path}")
        folder = dest/f"case_{idx:06d}"
        folder.mkdir()
        original = path.parent/"verifier/prompt.txt"
        row = dict(index=idx, csn=csn, groundtruth=old["groundtruth"], old_rank=old.get("rank_v1"),
                   old_error=old.get("error"), source_prompt=str(original), label=str(label),
                   rank_v1=None, status="failed")
        try:
            text = original.read_bytes().decode("utf-8")
            payload = json.loads(text.split("输入 JSON",1)[1])
            candidates = payload["root_cause_candidates"]
            sop = read_sop(with_top_level_sop(read(label)))
            if not sop:
                raise ValueError("缺少 SOP")
            prompt = text + "\n\n本案例 SOP\n" + sop
            (folder/"prompt.txt").write_bytes(prompt.encode())
            output, = model.chat([[{"role":"user","content":prompt}]], params, use_tqdm=False)
            answer = output.outputs[0].text
            (folder/"raw_responses.txt").write_text(answer,encoding="utf-8")
            ranking = response_json(answer)
            if isinstance(ranking, dict):
                ranking = ranking.get("ranking")
            ranking = complete_ranking(ranking,candidates,row)
            row.update(prediction_fields(ranking,row["groundtruth"],"structured_json"))
            row["status"] = "success"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        save(folder/"result.json", row)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/home/sbp/SIG27"))
    parser.add_argument("--max-model-len",type=int,default=16384)
    parser.add_argument("--worker",choices=CATEGORIES)
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        rows = worker(args.root,args.run,args.worker,args.max_model_len)
        save(args.run/args.worker/"rows.json",rows)
        return
    run = new_run(args.root/"runs","competition_verifier_sop")
    print(run,flush=True)

    def launch(pair_cat):
        i,cat = pair_cat
        folder = run/cat
        folder.mkdir()
        pair = f"{2*i},{2*i+1}"
        cmd = [sys.executable,"-u",__file__,"--worker",cat,"--run",str(run),"--root",str(args.root),
               "--max-model-len",str(args.max_model_len)]
        with (folder/"run.log").open("w") as log:
            subprocess.run(cmd,env={**os.environ,"ASCEND_RT_VISIBLE_DEVICES":pair,
                           "VLLM_WORKER_MULTIPROC_METHOD":"spawn"},stdout=log,stderr=subprocess.STDOUT,check=True)
        return read(folder/"rows.json")

    with ThreadPoolExecutor(4) as pool:
        groups = list(pool.map(launch,enumerate(CATEGORIES)))
    with (run/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category","version","count","failed","top1","top3","top5","mrr"])
        for cat,rows in [*zip(CATEGORIES,groups),("ALL",sum(groups,[]))]:
            for version,key in [("原始","old_rank"),("追加SOP","rank_v1")]:
                ranks = [r[key] for r in rows]
                failed = sum(bool(r["old_error"]) if key=="old_rank" else r["status"]=="failed" for r in rows)
                writer.writerow([cat,version,len(rows),failed,
                    *(sum(bool(v and v<=k) for v in ranks)/len(rows) for k in (1,3,5)),
                    sum(1/v for v in ranks if v)/len(rows)])
    print(run/"summary.csv",flush=True)


if __name__ == "__main__":
    main()
