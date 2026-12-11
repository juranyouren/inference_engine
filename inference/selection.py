# inference/selection.py
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import config
from inference.common import ensure_dir, load_json, save_json
from rule_inferencer.feature_schema import (
    EXCEPTION_EVENTS, FLASH_EVENTS, KPI_FIELDS, SYSLOG_GROUPS, kpi_segments, telemetry_dict,
)
from utils.public_functions import load_alarm_template


# ============================================================
# 2. selection 规范化
# ============================================================

SEGMENT_CHOICES = {"mix", "alarming"}
STAT_CHOICES = {"max", "min", "mean", "duration"}
KPI_CHOICES = SEGMENT_CHOICES | STAT_CHOICES


def build_selection_from_selector(selector_result: Any) -> Dict[str, Any]:
    """把 Selector / Refiner 输出规范化为标准 selection。"""

    def dedup_keep_order(seq: Iterable[Any]) -> List[Any]:
        seen = set()
        out = []
        for item in seq:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out

    def find_first_json(obj: Any) -> Optional[Dict[str, Any]]:
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                return None

        if isinstance(obj, dict):
            if "log" in obj and "kpi" in obj:
                return obj

            inner = obj.get("json")
            if isinstance(inner, dict) and "log" in inner and "kpi" in inner:
                return inner

            return None

        if isinstance(obj, list):
            for item in obj:
                found = find_first_json(item)
                if found is not None:
                    return found

        return None

    raw = find_first_json(selector_result)
    if raw is None:
        raise ValueError("未能从 selector/refiner 输出中提取有效 selection JSON")

    raw_log = raw.get("log", [])
    if isinstance(raw_log, str):
        raw_log = [raw_log]
    elif not isinstance(raw_log, list):
        raw_log = []

    # 保留具体日志模板名；为空时使用默认聚合特征。
    log = dedup_keep_order(item for item in raw_log if isinstance(item, str)) or ["template_occur_count"]

    raw_kpi = raw.get("kpi", {})
    if not isinstance(raw_kpi, dict):
        raw_kpi = {}

    normalized_kpi = {}
    for kpi, aliases in KPI_FIELDS.items():
        raw_values = next((raw_kpi[key] for key in aliases if raw_kpi.get(key)), [])
        if not isinstance(raw_values, list):
            raw_values = [raw_values] if raw_values else []

        valid_values = dedup_keep_order(
            [value for value in raw_values if isinstance(value, str) and value in KPI_CHOICES]
        )

        final_values = list(valid_values)

        if not any(value in SEGMENT_CHOICES for value in final_values):
            final_values.append("mix")

        if not any(value in STAT_CHOICES for value in final_values):
            final_values.append("mean")

        normalized_kpi[kpi] = dedup_keep_order(final_values)

    return {
        "log": log,
        "kpi": normalized_kpi,
    }


def training_feature_catalog(train_cases):
    """只用训练样本建立可提取的日志列和 KPI 字典，按稳定顺序冻结。"""
    fields = {group: set() for group in (*SYSLOG_GROUPS, "legacy", "kpi")}
    for case in train_cases:
        labels = case["semantic_labels"]
        logs = telemetry_dict(labels.get("anomaly_logs"))
        for group in SYSLOG_GROUPS:
            fields[group].update(telemetry_dict(logs.get(group)))
        for side in ("local", "remote"):
            flash = telemetry_dict(logs.get(f"{side}_flash"))
            if flash:
                fields["legacy"].add("flash_count")
                fields["legacy"].update(flash.keys() & FLASH_EVENTS)
            exceptions = telemetry_dict(logs.get(f"{side}_exception"))
            fields["legacy"].update(exceptions.keys() & EXCEPTION_EVENTS)
        kpis = telemetry_dict(labels.get("anomaly_kpi"))
        fields["kpi"].update(key for key in KPI_FIELDS if kpi_segments(kpis, key))
    if fields["syslog_brief"].intersection(FLASH_EVENTS):
        fields["legacy"].add("flash_count")
    return {group: sorted(names) for group, names in fields.items()}


def bind_training_selection(selection, catalog):
    """将组名和具体事件展开为固定列，所有测试样本使用同一份配置。"""
    options = {name: [name] for name in catalog["legacy"]}
    all_logs = list(catalog["legacy"])
    for group in SYSLOG_GROUPS:
        columns = [f"{group}:{name}" for name in catalog[group]]
        options[group] = columns
        all_logs.extend(columns)
        for name, column in zip(catalog[group], columns):
            options[column] = [column]
            options.setdefault(name, []).append(column)
    options["template_occur_count"] = all_logs
    selected = [col for key in selection["log"] for col in options.get(key, [])]
    return {
        "log": list(dict.fromkeys(selected or all_logs)),
        "kpi": {key: selection["kpi"][key] for key in catalog["kpi"]},
    }

# ============================================================
# 7. selection 文件 / Selector / Refiner
# ============================================================


def load_selection_from_jsonl(path: str) -> Dict[str, Any]:
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return build_selection_from_selector(records)


def resolve_selection_path(
    scenario: Dict[str, Any],
    selection_path: Optional[str],
) -> str:
    scenario_name = scenario["name"]
    candidates: List[Path] = []

    if selection_path:
        path = Path(selection_path)

        if path.is_file():
            return str(path)

        if path.is_dir():
            candidates.extend([
                path / scenario_name / getattr(
                    config,
                    "SELECTION_FILE_NAME",
                    "selection.json",
                ),
                path / scenario_name / "selector" / "res.jsonl",
                path / getattr(
                    config,
                    "SELECTION_FILE_NAME",
                    "selection.json",
                ),
                path / "selector" / "res.jsonl",
            ])
    else:
        predict_res_dir = getattr(config, "PREDICT_RES_DIR", None)
        base_res_dir = getattr(config, "BASE_RES_DIR", None)

        if predict_res_dir:
            base = Path(predict_res_dir)
            candidates.extend([
                base / scenario_name / getattr(
                    config,
                    "SELECTION_FILE_NAME",
                    "selection.json",
                ),
                base / scenario_name / "selector" / "res.jsonl",
                base / "selection" / f"{scenario_name}.json",
            ])

        if base_res_dir:
            base = Path(base_res_dir)
            candidates.extend([
                base / "selection" / f"{scenario_name}.json",
                base / "selection" / getattr(
                    config,
                    "SELECTION_FILE_NAME",
                    "selection.json",
                ),
            ])

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        f"未找到场景 {scenario_name} 的 selection 文件。\n"
        "请用 --selection-path 指定 selection.json、selector/res.jsonl "
        "或包含这些文件的目录。\n"
        "已尝试：\n"
        + "\n".join(str(path) for path in candidates)
    )


def load_selection(
    scenario: Dict[str, Any],
    selection_path: Optional[str],
) -> Dict[str, Any]:
    real_path = resolve_selection_path(scenario, selection_path)

    if real_path.endswith(".jsonl"):
        selection = load_selection_from_jsonl(real_path)
    else:
        selection = build_selection_from_selector(load_json(real_path))

    print(f"[Selection][file] {scenario['name']} 使用: {real_path}")
    return selection


def _lazy_import_selector_refiner():
    try:
        from llm_inference.selector_refiner import LLMEngine, Selector, Refiner
    except ImportError as exc:
        raise ImportError(
            "selection-source=selector/selector_refiner 需要 "
            "llm_inference/selector_refiner.py"
        ) from exc

    return LLMEngine, Selector, Refiner


def load_alarm_template_compat(alarm_type: str):
    template_dir = getattr(config, "TEMPLATE_DIR", None)

    if template_dir:
        try:
            return load_alarm_template(
                alarm_type,
                template_dir=template_dir,
            )
        except TypeError:
            pass

    return load_alarm_template(alarm_type)


def generate_selection_by_selector(
    scenario: Dict[str, Any],
    output_dir: str,
    *,
    engine=None,
    template: Optional[Dict[str, Any]] = None,
    catalog=None,
    training_prompt=True,
) -> Dict[str, Any]:
    LLMEngine, Selector, _Refiner = _lazy_import_selector_refiner()

    selector_ex_num = getattr(config, "SELECTOR_EX_NUM", 1)

    if engine is None:
        engine = LLMEngine.get_instance(
            model_path=getattr(config, "MODEL_PATH"),
            gpu_memory_utilization=0.9,
            max_model_len=16384,
        )
    selector = Selector(engine, "SELECTOR")
    if catalog is not None and training_prompt:
        from llm_inference.prompts import TRAINING_SELECTOR_PROMPT
        selector.prompt = TRAINING_SELECTOR_PROMPT

    if template is None:
        template = load_alarm_template_compat(scenario["alarm_type"])

    selector_output_dir = os.path.join(output_dir, "selector")
    ensure_dir(selector_output_dir)

    selector_result = selector.select(
        [template],
        selector_output_dir,
        selector_ex_num,
    )

    try:
        selection = build_selection_from_selector(selector_result)
    except ValueError:
        if catalog is None or hasattr(engine, "selector_samples"):
            raise
        print("[Selector] 无可解析的配置，按训练字段目录生成 selection")
        selection = build_selection_from_selector({"log": ["template_occur_count"], "kpi": {}})
    if catalog is not None:
        selection = bind_training_selection(selection, catalog)
    save_json(
        selection,
        os.path.join(output_dir, "selection_selector.json"),
    )
    return selection


def refine_selection_by_tree_summary(
    scenario: Dict[str, Any],
    previous_selection: Dict[str, Any],
    tree_summary: Dict[str, Any],
    output_dir: str,
    round_id: int,
) -> Dict[str, Any]:
    LLMEngine, _Selector, Refiner = _lazy_import_selector_refiner()

    model_path = getattr(config, "MODEL_PATH")
    refiner_ex_num = getattr(config, "REFINER_EX_NUM", 1)

    engine = LLMEngine.get_instance(
        model_path=model_path,
        gpu_memory_utilization=0.9,
        max_model_len=16384,
    )
    refiner = Refiner(engine, "REFINER")

    template = load_alarm_template_compat(scenario["alarm_type"])

    refiner_output_dir = os.path.join(
        output_dir,
        f"refiner_round_{round_id}",
    )
    ensure_dir(refiner_output_dir)

    refiner_result = refiner.refine(
        [template],
        refiner_output_dir,
        refiner_ex_num,
        selection=previous_selection,
        summary=tree_summary,
    )

    try:
        refined_selection = build_selection_from_selector(refiner_result)
    except ValueError as exc:
        fallback_path = os.path.join(
            output_dir,
            f"refiner_fallback_round_{round_id}.json",
        )
        save_json({
            "reason": str(exc),
            "fallback": "previous_selection",
            "previous_selection": previous_selection,
            "refiner_output_dir": refiner_output_dir,
        }, fallback_path)
        print(
            f"[Refiner] round={round_id} 未输出有效 selection，"
            f"沿用上一版。详情: {fallback_path}"
        )
        refined_selection = previous_selection

    save_json(
        refined_selection,
        os.path.join(
            output_dir,
            f"selection_refined_round_{round_id}.json",
        ),
    )

    return refined_selection


def build_tree_summary_for_refiner(
    tree_payload: Dict[str, Any],
) -> Dict[str, Any]:
    def compact_features(features: Any) -> Dict[str, Any]:
        if not isinstance(features, dict):
            return {}

        important = []
        for name, value in features.items():
            if isinstance(value, (int, float)):
                if value == 0:
                    continue
                priority = abs(float(value))
            else:
                if value is None or value is False:
                    continue
                if isinstance(value, str) and not value:
                    continue
                if isinstance(value, (list, dict)) and not value:
                    continue
                priority = 1.0
            important.append((priority, str(name), value))

        important.sort(key=lambda item: (-item[0], item[1]))
        limit = getattr(config, "REFINER_FEATURES_PER_CASE", 20)
        return {
            name: value
            for _priority, name, value in important[:limit]
        }

    wrong_cases = []
    correct_cases = []

    for item in tree_payload.get("results", []):
        compact = {
            "case_idx": item.get("case_idx"),
            "alarm_type": item.get("alarm_type"),
            "groundtruth": item.get("groundtruth"),
            "pred_top1_rc": item.get("pred_top1_rc"),
            "pred_rc": item.get("pred_rc"),
            "cot": item.get("cot"),
            "rank": item.get("rank"),
            "important_nonzero_features": compact_features(item.get("features")),
        }

        if item.get("is_correct") is True:
            correct_cases.append(compact)
        elif item.get("is_correct") is False:
            wrong_cases.append(compact)

    return {
        "summary": tree_payload.get("summary", {}),
        "wrong_cases": wrong_cases[:getattr(config, "REFINER_WRONG_CASE_LIMIT", 8)],
        "correct_cases": correct_cases[:getattr(config, "REFINER_CORRECT_CASE_LIMIT", 2)],
        "note": (
            "wrong_cases 是当前 selection 下决策树预测错误的样本；"
            "Refiner 应优先根据这些样本调整 log/kpi 特征选择。"
        ),
    }
