"""Ranking policy for the 2026-12-11 SIG27 tree snapshot."""
import re
from collections import Counter

BGP = "BGP邻接状态改变"
INTERFACE = "接口状态DOWN"
BANDWIDTH = "入方向带宽利用率过高"
OFFLINE = "网络设备掉线"
PEAK_FEATURE = "anomaly_kpi-offline_loss_rate-max_alarming"


def cause_id(label):
    match = re.match(r"根因\s*(\d+)(?!\d)", str(label))
    return int(match[1]) if match else None


def status_candidate(category, case):
    info = case["semantic_labels"].get("other_info") or {}
    if category == BGP:
        remote = (info.get("device_info") or {}).get("remote_device") or {}
        state = remote.get("resource_status") or case.get("sig27_evidence", {}).get("remote_resource_status")
        if state == "Pre-running":
            return 1
    if category == INTERFACE:
        echo = info.get("command_echo_info") or {}
        if (echo.get("local_interface_status"), echo.get("remote_interface_status")) == (
            "DOWN", "Administratively DOWN"
        ):
            return 4
    return None


def supported_status(category, training):
    observed = Counter()
    for case in training:
        candidate = status_candidate(category, case)
        if candidate is not None:
            observed[candidate, cause_id(case["root_cause"])] += 1
    return {n for n, actual in observed if n == actual and observed[n, n] >= 3
            and all(target != n or label == n for target, label in observed)}


def rerank(category, case, ranking, supported):
    target = status_candidate(category, case)
    if target not in supported:
        target = None
    ratio = case.get("sig27_evidence", {}).get("alarm_ratio")
    if category == BANDWIDTH and ratio is not None and ratio > 1.10 and cause_id(ranking[0]) in (2, 3, 4):
        target = 5
    matches = [name for name in ranking if target is not None and cause_id(name) == target]
    if len(matches) == 1:
        return matches + [name for name in ranking if name != matches[0]]
    return ranking
