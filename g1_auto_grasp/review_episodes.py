#!/usr/bin/env python3
"""Zero-dependency local web Episode Reviewer & Quality Inspector for G1 teleop runs.

Works on Windows and Ubuntu using only Python stdlib + numpy.
Non-destructive: annotations and trim intervals are saved to <episode_dir>/review.json.

Usage:
  python review_episodes.py --open
  python review_episodes.py --runs-dir d:\\Antigravity\\g1_auto_grasp\\runs --port 18600 --open
  python review_episodes.py --inspect d:\\Antigravity\\g1_auto_grasp\\runs\\teleop_ep_20261226_144212
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse
import webbrowser

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS = SCRIPT_DIR / "runs"
VALID_OUTCOMES = ("unlabeled", "success", "recovery_success", "fail", "discard")
_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

_ARM_NAMES = [
    "L_ShPitch", "L_ShRoll", "L_ShYaw", "L_Elbow", "L_WrRoll", "L_WrPitch", "L_WrYaw",
    "R_ShPitch", "R_ShRoll", "R_ShYaw", "R_Elbow", "R_WrRoll", "R_WrPitch", "R_WrYaw",
]


def _read_json_safe(path: Path, default: Optional[dict] = None) -> dict:
    if not path.is_file():
        return dict(default or {})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else dict(default or {})
    except Exception:
        return dict(default or {})


def _read_events(events_path: Path) -> List[dict]:
    rows = []  # type: List[dict]
    with events_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception:
                continue
    return rows


def _is_valid_ep_name(name: str) -> bool:
    if not name or "/" in name or "\\" in name or ".." in name:
        return False
    return True


def _normalize_review(review_obj: dict, fallback_outcome: str = "unlabeled") -> dict:
    outcome = str(review_obj.get("outcome") or fallback_outcome or "unlabeled").strip()
    if outcome not in VALID_OUTCOMES:
        outcome = "unlabeled"
    ts = review_obj.get("trim_start_s")
    te = review_obj.get("trim_end_s")
    trim_start = float(ts) if isinstance(ts, (int, float)) and math.isfinite(float(ts)) else None
    trim_end = float(te) if isinstance(te, (int, float)) and math.isfinite(float(te)) else None
    notes = str(review_obj.get("notes") or "")
    return {
        "outcome": outcome,
        "trim_start_s": trim_start,
        "trim_end_s": trim_end,
        "notes": notes,
        "updated_utc": review_obj.get("updated_utc"),
    }


def _count_frame_files(ep_dir: Path) -> Dict[str, int]:
    fdir = ep_dir / "frames"
    out = {"front": 0, "left_wrist": 0, "right_wrist": 0}
    if not fdir.is_dir():
        return out
    for p in fdir.iterdir():
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        n = p.name.lower()
        if n.startswith("left_wrist_"):
            out["left_wrist"] += 1
        elif n.startswith("right_wrist_"):
            out["right_wrist"] += 1
        elif n.startswith("rgb_") or n.startswith("front_"):
            out["front"] += 1
    return out


def _compute_metrics_from_rows(
    ep_dir: Path,
    rows: List[dict],
    summary: dict,
    review: dict,
) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "name": ep_dir.name,
            "episode_dir": str(ep_dir),
            "steps": 0,
            "duration_s": 0.0,
            "avg_hz": 0.0,
            "dt_ms_p50": 0.0,
            "dt_ms_p95": 0.0,
            "dt_ms_max": 0.0,
            "gap_over_150ms_count": 0,
            "max_track_err_deg": 0.0,
            "p95_track_err_deg": 0.0,
            "max_abs_tau": 0.0,
            "camera_counts": _count_frame_files(ep_dir),
            "referenced_frames": {"front": 0, "left_wrist": 0, "right_wrist": 0},
            "active_span_s": None,
            "outcome": review["outcome"],
            "review": review,
        }

    t_vals = np.array([float(r.get("t_rel_s", 0.0)) for r in rows], dtype=float)
    dur_s = float(max(0.0, t_vals[-1] - t_vals[0])) if n >= 2 else float(summary.get("duration_s", 0.0))
    avg_hz = float(n / max(dur_s, 1e-3)) if dur_s > 0 else float(summary.get("avg_hz", 0.0))

    if n >= 2:
        dts_ms = np.diff(t_vals) * 1000.0
        dts_ms = np.maximum(0.0, dts_ms)
        dt_p50 = float(np.percentile(dts_ms, 50))
        dt_p95 = float(np.percentile(dts_ms, 95))
        dt_max = float(np.max(dts_ms))
        gap_cnt = int(np.sum(dts_ms > 150.0))
    else:
        dt_p50 = dt_p95 = dt_max = 0.0
        gap_cnt = 0

    err_list = []  # type: List[float]
    max_tau = 0.0
    prev_q = None
    active_times = []  # type: List[float]
    ref_front = set()
    ref_lw = set()
    ref_rw = set()

    for r in rows:
        q = r.get("arm_q")
        c = r.get("arm_cmd")
        if isinstance(q, list) and len(q) == 14:
            qa = np.asarray(q, dtype=float)
            if isinstance(c, list) and len(c) == 14:
                ca = np.asarray(c, dtype=float)
                err_list.append(float(np.degrees(np.max(np.abs(ca - qa)))))
            if prev_q is not None and float(np.max(np.abs(qa - prev_q))) > 0.003:
                active_times.append(float(r.get("t_rel_s", 0.0)))
            prev_q = qa
        tau = r.get("arm_tau")
        if isinstance(tau, list) and tau:
            m_t = float(np.max(np.abs(np.asarray(tau, dtype=float))))
            if m_t > max_tau:
                max_tau = m_t
        rf = r.get("rgb_frame")
        if isinstance(rf, str) and rf:
            ref_front.add(rf)
        lf = r.get("left_wrist_frame")
        if isinstance(lf, str) and lf:
            ref_lw.add(lf)
        rwf = r.get("right_wrist_frame")
        if isinstance(rwf, str) and rwf:
            ref_rw.add(rwf)

    max_err = float(np.max(err_list)) if err_list else 0.0
    p95_err = float(np.percentile(err_list, 95)) if err_list else 0.0
    active_span = [round(active_times[0], 3), round(active_times[-1], 3)] if active_times else None
    file_counts = _count_frame_files(ep_dir)

    return {
        "name": ep_dir.name,
        "episode_dir": str(ep_dir),
        "steps": int(n),
        "duration_s": round(dur_s, 3),
        "avg_hz": round(avg_hz, 2),
        "dt_ms_p50": round(dt_p50, 2),
        "dt_ms_p95": round(dt_p95, 2),
        "dt_ms_max": round(dt_max, 2),
        "gap_over_150ms_count": int(gap_cnt),
        "max_track_err_deg": round(max_err, 2),
        "p95_track_err_deg": round(p95_err, 2),
        "max_abs_tau": round(max_tau, 3),
        "camera_counts": file_counts,
        "referenced_frames": {
            "front": len(ref_front),
            "left_wrist": len(ref_lw),
            "right_wrist": len(ref_rw),
        },
        "active_span_s": active_span,
        "outcome": review["outcome"],
        "review": review,
    }


def inspect_episode(ep_dir: Path) -> dict:
    ep_dir = Path(ep_dir)
    events_path = ep_dir / "events.jsonl"
    if not events_path.is_file():
        raise FileNotFoundError("Missing events.jsonl in %s" % ep_dir)
    summary = _read_json_safe(ep_dir / "summary.json")
    raw_review = _read_json_safe(ep_dir / "review.json")
    review = _normalize_review(raw_review, fallback_outcome=str(summary.get("outcome") or "unlabeled"))
    rows = _read_events(events_path)
    return _compute_metrics_from_rows(ep_dir, rows, summary, review)


def load_episode_timeline(ep_dir: Path, max_points: int = 2500) -> dict:
    ep_dir = Path(ep_dir)
    events_path = ep_dir / "events.jsonl"
    if not events_path.is_file():
        raise FileNotFoundError("Missing events.jsonl in %s" % ep_dir)
    manifest = _read_json_safe(ep_dir / "manifest.json")
    summary = _read_json_safe(ep_dir / "summary.json")
    raw_review = _read_json_safe(ep_dir / "review.json")
    review = _normalize_review(raw_review, fallback_outcome=str(summary.get("outcome") or "unlabeled"))
    rows = _read_events(events_path)
    metrics = _compute_metrics_from_rows(ep_dir, rows, summary, review)

    total = len(rows)
    if total > max_points and max_points >= 2:
        stride = max(1, int(math.ceil(total / float(max_points))))
        sampled = rows[::stride]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
    else:
        stride = 1
        sampled = rows

    step_arr = []  # type: List[int]
    t_arr = []  # type: List[float]
    arm_q_deg = []  # type: List[List[float]]
    arm_cmd_deg = []  # type: List[List[float]]
    track_err_deg = []  # type: List[float]
    arm_tau = []  # type: List[Optional[List[float]]]
    hand_q = []  # type: List[Optional[List[float]]]
    rgb_frame = []  # type: List[Optional[str]]
    lw_frame = []  # type: List[Optional[str]]
    rw_frame = []  # type: List[Optional[str]]

    for r in sampled:
        step_arr.append(int(r.get("step", 0)))
        t_arr.append(round(float(r.get("t_rel_s", 0.0)), 4))
        q = r.get("arm_q")
        c = r.get("arm_cmd")
        if isinstance(q, list) and len(q) == 14:
            qd = [round(math.degrees(float(x)), 2) for x in q]
        else:
            qd = [0.0] * 14
        if isinstance(c, list) and len(c) == 14:
            cd = [round(math.degrees(float(x)), 2) for x in c]
        else:
            cd = [0.0] * 14
        arm_q_deg.append(qd)
        arm_cmd_deg.append(cd)
        track_err_deg.append(round(max(abs(a - b) for a, b in zip(cd, qd)), 2))

        tau = r.get("arm_tau")
        if isinstance(tau, list) and len(tau) == 14:
            arm_tau.append([round(float(x), 3) for x in tau])
        else:
            arm_tau.append(None)

        hq = r.get("hand_q")
        if isinstance(hq, list) and len(hq) == 12:
            hand_q.append([round(float(x), 3) for x in hq])
        else:
            hand_q.append(None)

        rgb_frame.append(r.get("rgb_frame") if isinstance(r.get("rgb_frame"), str) else None)
        lw_frame.append(r.get("left_wrist_frame") if isinstance(r.get("left_wrist_frame"), str) else None)
        rw_frame.append(r.get("right_wrist_frame") if isinstance(r.get("right_wrist_frame"), str) else None)

    return {
        "name": ep_dir.name,
        "manifest": manifest,
        "summary": summary,
        "review": review,
        "metrics": metrics,
        "total_steps": int(total),
        "stride": int(stride),
        "arm_names": _ARM_NAMES,
        "timeline": {
            "step": step_arr,
            "t_rel_s": t_arr,
            "arm_q_deg": arm_q_deg,
            "arm_cmd_deg": arm_cmd_deg,
            "track_err_deg": track_err_deg,
            "arm_tau": arm_tau,
            "hand_q": hand_q,
            "rgb_frame": rgb_frame,
            "left_wrist_frame": lw_frame,
            "right_wrist_frame": rw_frame,
        },
    }


def _list_episodes(runs_dir: Path) -> List[dict]:
    if not runs_dir.is_dir():
        return []
    eps = []  # type: List[Path]
    for p in runs_dir.iterdir():
        if p.is_dir() and p.name.startswith("teleop_ep_") and (p / "events.jsonl").is_file():
            eps.append(p)
    eps.sort(key=lambda x: x.name, reverse=True)
    out = []  # type: List[dict]
    for p in eps:
        try:
            out.append(inspect_episode(p))
        except Exception as exc:
            out.append({
                "name": p.name,
                "episode_dir": str(p),
                "steps": 0,
                "duration_s": 0.0,
                "avg_hz": 0.0,
                "outcome": "unlabeled",
                "error": "%s: %s" % (type(exc).__name__, exc),
                "camera_counts": {"front": 0, "left_wrist": 0, "right_wrist": 0},
            })
    return out


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>G1 遥操数据回看与质检器</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171d27; --border: #283244; --text: #e6ecf5;
    --muted: #8f9bb3; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; overflow: hidden; }
  aside { width: 290px; background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; }
  aside header { padding: 14px 16px; border-bottom: 1px solid var(--border); font-weight: 600; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }
  .ep-list { overflow-y: auto; flex: 1; padding: 8px; }
  .ep-item { padding: 10px 12px; border: 1px solid transparent; border-radius: 8px; margin-bottom: 6px; cursor: pointer; background: rgba(255,255,255,0.02); }
  .ep-item:hover { border-color: var(--border); }
  .ep-item.active { border-color: var(--accent); background: rgba(56,189,248,0.1); }
  .ep-name { font-size: 13px; font-weight: 600; word-break: break-all; }
  .ep-sub { font-size: 11px; color: var(--muted); margin-top: 4px; display: flex; justify-content: space-between; }
  .badge { display: inline-block; font-size: 10px; padding: 1px 6px; border-radius: 10px; margin-top: 5px; background: #334155; color: #e2e8f0; }
  .badge.success { background: rgba(34,197,94,0.2); color: #4ade80; }
  .badge.recovery_success { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .badge.fail, .badge.discard { background: rgba(239,68,68,0.2); color: #f87171; }
  main { flex: 1; display: flex; flex-direction: column; overflow-y: auto; padding: 14px 18px; gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 8px; }
  .metric { background: rgba(255,255,255,0.025); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 15px; font-weight: 600; margin-top: 2px; }
  .views { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
  .view-box { background: #090c10; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
  .view-box .lbl { font-size: 11px; color: var(--muted); padding: 5px 8px; border-bottom: 1px solid var(--border); }
  .view-box img { width: 100%; height: 260px; object-fit: contain; background: #090c10; display: block; }
  .view-box.hidden { display: none; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .controls input[type=range] { flex: 1; min-width: 180px; }
  button, select, input[type=text], input[type=number] {
    background: #1f2735; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 12px;
  }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; font-weight: 600; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }
  .tabs button.active { background: rgba(56,189,248,0.2); border-color: var(--accent); color: var(--accent); }
  canvas { width: 100%; height: 240px; background: #0b0f16; border: 1px solid var(--border); border-radius: 8px; display: block; cursor: crosshair; }
  .review-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .review-row input[type=text] { flex: 1; min-width: 220px; }
  .status-msg { font-size: 12px; color: var(--ok); }
</style>
</head>
<body>
<aside>
  <header>
    <span>G1 遥操数据列表</span>
    <button id="btnRefresh" title="刷新">刷新</button>
  </header>
  <div class="ep-list" id="epList"></div>
</aside>
<main>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <strong id="epTitle">请选择左侧一条示范数据</strong>
      <span id="strideInfo" style="font-size:11px;color:var(--muted);"></span>
    </div>
    <div class="metrics" id="metricsBox"></div>
  </div>

  <div class="card views">
    <div class="view-box" id="boxFront">
      <div class="lbl" id="lblFront">前视 D435i (front)</div>
      <img id="imgFront" alt="front" />
    </div>
    <div class="view-box hidden" id="boxLeft">
      <div class="lbl" id="lblLeft">左手背 (left_wrist)</div>
      <img id="imgLeft" alt="left_wrist" />
    </div>
    <div class="view-box hidden" id="boxRight">
      <div class="lbl" id="lblRight">右手背 (right_wrist)</div>
      <img id="imgRight" alt="right_wrist" />
    </div>
  </div>

  <div class="card controls">
    <button id="btnPrev">◀ 上一拍</button>
    <button id="btnPlay" class="primary">播放</button>
    <button id="btnNext">下一拍 ▶</button>
    <select id="selSpeed">
      <option value="0.5">0.5x</option>
      <option value="1" selected>1x</option>
      <option value="2">2x</option>
    </select>
    <input type="range" id="scrubber" min="0" max="0" value="0" />
    <span id="timeLabel" style="font-size:12px;font-family:monospace;min-width:155px;text-align:right;">0.00s (0 / 0)</span>
  </div>

  <div class="card">
    <div class="tabs" id="chartTabs">
      <button data-tab="left_arm" class="active">左臂 7 轴 (°)</button>
      <button data-tab="right_arm">右臂 7 轴 (°)</button>
      <button data-tab="track_err">跟随误差 |cmd-q| (°)</button>
      <button data-tab="arm_tau">估计力矩 tau_est</button>
      <button data-tab="hands">灵巧手 q (12D)</button>
    </div>
    <canvas id="chartCanvas" width="1200" height="240"></canvas>
  </div>

  <div class="card">
    <div class="review-row">
      <label>结果:
        <select id="selOutcome">
          <option value="unlabeled">unlabeled (未标注)</option>
          <option value="success">success (首次成功)</option>
          <option value="recovery_success">recovery_success (纠偏成功)</option>
          <option value="fail">fail (失败)</option>
          <option value="discard">discard (废段)</option>
        </select>
      </label>
      <button id="btnSetStart">设为起点</button>
      <input type="number" step="0.01" id="inStart" placeholder="trim_start_s" style="width:95px;" />
      <button id="btnSetEnd">设为终点</button>
      <input type="number" step="0.01" id="inEnd" placeholder="trim_end_s" style="width:95px;" />
      <button id="btnAutoTrim">自动活跃区间</button>
      <input type="text" id="inNotes" placeholder="备注（如滑移、孔口卡滞、方向正常）..." />
      <button id="btnSave" class="primary">保存标注</button>
      <span class="status-msg" id="saveStatus"></span>
    </div>
  </div>
</main>
<script>
const COLORS = ["#38bdf8","#22c55e","#f59e0b","#ef4444","#a78bfa","#f472b6","#2dd4bf","#fb923c","#84cc16","#e879f9","#60a5fa","#facc15"];
let state = { episodes: [], current: null, idx: 0, tab: "left_arm", playing: false, timer: null };

function qs(id) { return document.getElementById(id); }

async function loadEpisodes(selectName) {
  const res = await fetch("/api/episodes");
  state.episodes = await res.json();
  const list = qs("epList");
  list.innerHTML = "";
  if (!state.episodes.length) {
    list.innerHTML = '<div style="padding:12px;color:var(--muted);font-size:12px;">runs 目录下暂无 teleop_ep_* 数据。</div>';
    return;
  }
  state.episodes.forEach(ep => {
    const div = document.createElement("div");
    div.className = "ep-item" + (state.current && state.current.name === ep.name ? " active" : "");
    const cc = ep.camera_counts || {};
    div.innerHTML = `
      <div class="ep-name">${ep.name}</div>
      <div class="ep-sub"><span>${ep.steps} 拍 · ${ep.duration_s}s</span><span>${ep.avg_hz} Hz</span></div>
      <div class="ep-sub"><span>前:${cc.front||0} 左:${cc.left_wrist||0} 右:${cc.right_wrist||0}</span></div>
      <span class="badge ${ep.outcome || 'unlabeled'}">${ep.outcome || 'unlabeled'}</span>
    `;
    div.onclick = () => selectEpisode(ep.name);
    list.appendChild(div);
  });
  const target = selectName || (state.current ? state.current.name : state.episodes[0].name);
  if (target && (!state.current || state.current.name !== target)) {
    await selectEpisode(target);
  }
}

async function selectEpisode(name) {
  stopPlay();
  const res = await fetch("/api/episode/" + encodeURIComponent(name));
  if (!res.ok) return;
  const data = await res.json();
  state.current = data;
  state.idx = 0;
  Array.from(document.querySelectorAll(".ep-item")).forEach(el => {
    el.classList.toggle("active", el.querySelector(".ep-name").textContent === name);
  });
  qs("epTitle").textContent = name;
  qs("strideInfo").textContent = data.stride > 1 ? `已抽样显示 (stride=${data.stride}, 原始 ${data.total_steps} 拍)` : `完整显示 (${data.total_steps} 拍)`;
  const m = data.metrics;
  const cc = m.camera_counts || {};
  const spanStr = m.active_span_s ? `${m.active_span_s[0]}s ~ ${m.active_span_s[1]}s` : "-";
  const cards = [
    ["总步数", m.steps], ["时长", m.duration_s + " s"], ["平均频率", m.avg_hz + " Hz"],
    ["dt p95 / max", `${m.dt_ms_p95} / ${m.dt_ms_max} ms`],
    ["超150ms间隔", m.gap_over_150ms_count],
    ["跟踪误差 p95/max", `${m.p95_track_err_deg}° / ${m.max_track_err_deg}°`],
    ["最大|tau_est|", m.max_abs_tau],
    ["帧数(前/左/右)", `${cc.front||0} / ${cc.left_wrist||0} / ${cc.right_wrist||0}`],
    ["建议活跃段", spanStr],
  ];
  qs("metricsBox").innerHTML = cards.map(([k,v]) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

  const tl = data.timeline;
  const hasL = tl.left_wrist_frame.some(Boolean) || (cc.left_wrist || 0) > 0;
  const hasR = tl.right_wrist_frame.some(Boolean) || (cc.right_wrist || 0) > 0;
  qs("boxLeft").classList.toggle("hidden", !hasL);
  qs("boxRight").classList.toggle("hidden", !hasR);

  qs("scrubber").max = Math.max(0, tl.step.length - 1);
  qs("scrubber").value = 0;

  const rv = data.review || {};
  qs("selOutcome").value = rv.outcome || "unlabeled";
  qs("inStart").value = rv.trim_start_s != null ? rv.trim_start_s : "";
  qs("inEnd").value = rv.trim_end_s != null ? rv.trim_end_s : "";
  qs("inNotes").value = rv.notes || "";
  qs("saveStatus").textContent = "";
  renderAt(0);
}

function nearestFrame(arr, idx) {
  if (arr[idx]) return arr[idx];
  for (let i = idx - 1; i >= 0; i--) if (arr[i]) return arr[i];
  for (let i = idx + 1; i < arr.length; i++) if (arr[i]) return arr[i];
  return null;
}

function renderAt(idx) {
  if (!state.current) return;
  const tl = state.current.timeline;
  if (!tl.step.length) return;
  idx = Math.max(0, Math.min(tl.step.length - 1, idx));
  state.idx = idx;
  qs("scrubber").value = idx;
  qs("timeLabel").textContent = `${tl.t_rel_s[idx].toFixed(2)}s (step ${tl.step[idx]} / ${state.current.total_steps})`;

  const base = "/files/" + encodeURIComponent(state.current.name) + "/";
  const f = nearestFrame(tl.rgb_frame, idx);
  if (f) { const u = base + f; if (qs("imgFront").dataset.u !== u) { qs("imgFront").src = u; qs("imgFront").dataset.u = u; } }
  const l = nearestFrame(tl.left_wrist_frame, idx);
  if (l) { const u = base + l; if (qs("imgLeft").dataset.u !== u) { qs("imgLeft").src = u; qs("imgLeft").dataset.u = u; } }
  const r = nearestFrame(tl.right_wrist_frame, idx);
  if (r) { const u = base + r; if (qs("imgRight").dataset.u !== u) { qs("imgRight").src = u; qs("imgRight").dataset.u = u; } }
  drawChart();
}

function drawChart() {
  const canvas = qs("chartCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!state.current || !state.current.timeline.t_rel_s.length) return;

  const tl = state.current.timeline;
  const n = tl.t_rel_s.length;
  const t0 = tl.t_rel_s[0], t1 = Math.max(t0 + 1e-3, tl.t_rel_s[n - 1]);
  const padL = 52, padR = 16, padT = 18, padB = 26;
  const pw = W - padL - padR, ph = H - padT - padB;

  let series = [];
  if (state.tab === "left_arm") {
    for (let j = 0; j < 7; j++) {
      series.push({ data: tl.arm_q_deg.map(a => a[j]), color: COLORS[j], dashed: false });
      series.push({ data: tl.arm_cmd_deg.map(a => a[j]), color: COLORS[j], dashed: true });
    }
  } else if (state.tab === "right_arm") {
    for (let j = 0; j < 7; j++) {
      series.push({ data: tl.arm_q_deg.map(a => a[7+j]), color: COLORS[j], dashed: false });
      series.push({ data: tl.arm_cmd_deg.map(a => a[7+j]), color: COLORS[j], dashed: true });
    }
  } else if (state.tab === "track_err") {
    series.push({ data: tl.track_err_deg, color: "#f59e0b", dashed: false });
  } else if (state.tab === "arm_tau") {
    for (let j = 0; j < 14; j++) {
      series.push({ data: tl.arm_tau.map(a => a ? a[j] : 0), color: COLORS[j % COLORS.length], dashed: j >= 7 });
    }
  } else if (state.tab === "hands") {
    for (let j = 0; j < 12; j++) {
      series.push({ data: tl.hand_q.map(a => a ? a[j] : 0), color: COLORS[j % COLORS.length], dashed: j >= 6 });
    }
  }

  let ymin = Infinity, ymax = -Infinity;
  series.forEach(s => s.data.forEach(v => { if (v < ymin) ymin = v; if (v > ymax) ymax = v; }));
  if (!isFinite(ymin) || !isFinite(ymax)) { ymin = -1; ymax = 1; }
  if (Math.abs(ymax - ymin) < 1e-3) { ymin -= 1; ymax += 1; }
  const margin = 0.08 * (ymax - ymin); ymin -= margin; ymax += margin;

  const xOf = t => padL + ((t - t0) / (t1 - t0)) * pw;
  const yOf = v => padT + (1 - (v - ymin) / (ymax - ymin)) * ph;

  // Trim shade
  const ts = parseFloat(qs("inStart").value), te = parseFloat(qs("inEnd").value);
  if (!isNaN(ts) && !isNaN(te) && te > ts) {
    ctx.fillStyle = "rgba(34,197,94,0.12)";
    const xa = Math.max(padL, xOf(ts)), xb = Math.min(W - padR, xOf(te));
    ctx.fillRect(xa, padT, Math.max(0, xb - xa), ph);
  }

  // Grid & axes
  ctx.strokeStyle = "#223047"; ctx.lineWidth = 1; ctx.fillStyle = "#8f9bb3"; ctx.font = "11px monospace";
  for (let i = 0; i <= 4; i++) {
    const v = ymin + (ymax - ymin) * (i / 4);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(1), 6, y + 4);
  }
  ctx.fillText(t0.toFixed(1) + "s", padL, H - 8);
  ctx.fillText(t1.toFixed(1) + "s", W - padR - 42, H - 8);

  // Curves
  series.forEach(s => {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.dashed ? 1.1 : 1.6;
    ctx.setLineDash(s.dashed ? [4, 3] : []);
    for (let i = 0; i < n; i++) {
      const x = xOf(tl.t_rel_s[i]), y = yOf(s.data[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // Playhead
  const px = xOf(tl.t_rel_s[state.idx]);
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
}

function stopPlay() {
  state.playing = false;
  qs("btnPlay").textContent = "播放";
  if (state.timer) { clearTimeout(state.timer); state.timer = null; }
}

function stepPlay() {
  if (!state.playing || !state.current) return;
  const tl = state.current.timeline;
  if (state.idx >= tl.step.length - 1) { stopPlay(); return; }
  const spd = parseFloat(qs("selSpeed").value) || 1.0;
  const dt = Math.max(20, Math.min(250, ((tl.t_rel_s[state.idx + 1] - tl.t_rel_s[state.idx]) * 1000) / spd));
  renderAt(state.idx + 1);
  state.timer = setTimeout(stepPlay, dt);
}

qs("btnRefresh").onclick = () => loadEpisodes();
qs("btnPrev").onclick = () => { stopPlay(); renderAt(state.idx - 1); };
qs("btnNext").onclick = () => { stopPlay(); renderAt(state.idx + 1); };
qs("btnPlay").onclick = () => {
  if (state.playing) stopPlay();
  else { state.playing = true; qs("btnPlay").textContent = "暂停"; stepPlay(); }
};
qs("scrubber").oninput = e => { stopPlay(); renderAt(parseInt(e.target.value, 10)); };
qs("chartCanvas").onclick = e => {
  if (!state.current) return;
  const rect = e.target.getBoundingClientRect();
  const relX = (e.clientX - rect.left) / rect.width;
  const padL = 52 / 1200, padR = 16 / 1200;
  const frac = Math.max(0, Math.min(1, (relX - padL) / (1 - padL - padR)));
  const tl = state.current.timeline;
  renderAt(Math.round(frac * (tl.step.length - 1)));
};
Array.from(document.querySelectorAll("#chartTabs button")).forEach(btn => {
  btn.onclick = () => {
    Array.from(document.querySelectorAll("#chartTabs button")).forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    drawChart();
  };
});
qs("btnSetStart").onclick = () => {
  if (!state.current) return;
  qs("inStart").value = state.current.timeline.t_rel_s[state.idx].toFixed(3);
  drawChart();
};
qs("btnSetEnd").onclick = () => {
  if (!state.current) return;
  qs("inEnd").value = state.current.timeline.t_rel_s[state.idx].toFixed(3);
  drawChart();
};
qs("btnAutoTrim").onclick = () => {
  if (!state.current || !state.current.metrics.active_span_s) return;
  qs("inStart").value = state.current.metrics.active_span_s[0];
  qs("inEnd").value = state.current.metrics.active_span_s[1];
  drawChart();
};
qs("btnSave").onclick = async () => {
  if (!state.current) return;
  const body = {
    outcome: qs("selOutcome").value,
    trim_start_s: qs("inStart").value === "" ? null : parseFloat(qs("inStart").value),
    trim_end_s: qs("inEnd").value === "" ? null : parseFloat(qs("inEnd").value),
    notes: qs("inNotes").value,
  };
  const res = await fetch("/api/episode/" + encodeURIComponent(state.current.name) + "/review", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  if (res.ok) {
    qs("saveStatus").textContent = "已保存 review.json";
    await loadEpisodes(state.current.name);
  } else {
    qs("saveStatus").textContent = "保存失败";
  }
};
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
  if (e.code === "Space") { e.preventDefault(); qs("btnPlay").click(); }
  else if (e.code === "ArrowLeft") { stopPlay(); renderAt(state.idx - 1); }
  else if (e.code === "ArrowRight") { stopPlay(); renderAt(state.idx + 1); }
});
loadEpisodes();
</script>
</body>
</html>
"""


def make_handler(runs_dir: Path):
    runs_root = Path(runs_dir).resolve()

    class ReviewHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: object) -> None:
            self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/" or path == "/index.html":
                return self._send_bytes(200, _INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            if path == "/api/episodes":
                return self._send_json(200, _list_episodes(runs_root))
            if path.startswith("/api/episode/"):
                name = path[len("/api/episode/"):].strip("/")
                if not _is_valid_ep_name(name):
                    return self._send_json(400, {"ok": False, "error": "invalid episode name"})
                ep_dir = (runs_root / name).resolve()
                if ep_dir.parent != runs_root or not ep_dir.is_dir():
                    return self._send_json(404, {"ok": False, "error": "episode not found"})
                try:
                    return self._send_json(200, load_episode_timeline(ep_dir))
                except Exception as exc:
                    return self._send_json(500, {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
            if path.startswith("/files/"):
                rest = path[len("/files/"):]
                if "/" not in rest:
                    return self._send_json(400, {"ok": False, "error": "invalid file path"})
                ep_name, rel = rest.split("/", 1)
                if not _is_valid_ep_name(ep_name):
                    return self._send_json(403, {"ok": False, "error": "forbidden"})
                ep_dir = (runs_root / ep_name).resolve()
                if ep_dir.parent != runs_root or not ep_dir.is_dir():
                    return self._send_json(404, {"ok": False, "error": "episode not found"})
                target = (ep_dir / rel).resolve()
                try:
                    target.relative_to(ep_dir)
                except ValueError:
                    return self._send_json(403, {"ok": False, "error": "path traversal blocked"})
                if not target.is_file():
                    return self._send_json(404, {"ok": False, "error": "file not found"})
                ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                return self._send_bytes(200, target.read_bytes(), ctype)
            return self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if not path.startswith("/api/episode/") or not path.endswith("/review"):
                return self._send_json(404, {"ok": False, "error": "not found"})
            inner = path[len("/api/episode/"):-len("/review")].strip("/")
            if not _is_valid_ep_name(inner):
                return self._send_json(400, {"ok": False, "error": "invalid episode name"})
            ep_dir = (runs_root / inner).resolve()
            if ep_dir.parent != runs_root or not ep_dir.is_dir():
                return self._send_json(404, {"ok": False, "error": "episode not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception as exc:
                return self._send_json(400, {"ok": False, "error": "invalid JSON: %s" % exc})
            outcome = str(body.get("outcome") or "unlabeled").strip()
            if outcome not in VALID_OUTCOMES:
                return self._send_json(400, {"ok": False, "error": "invalid outcome '%s'" % outcome})
            ts = body.get("trim_start_s")
            te = body.get("trim_end_s")
            if ts is not None and not isinstance(ts, (int, float)):
                return self._send_json(400, {"ok": False, "error": "trim_start_s must be number or null"})
            if te is not None and not isinstance(te, (int, float)):
                return self._send_json(400, {"ok": False, "error": "trim_end_s must be number or null"})
            review = {
                "outcome": outcome,
                "trim_start_s": round(float(ts), 3) if ts is not None else None,
                "trim_end_s": round(float(te), 3) if te is not None else None,
                "notes": str(body.get("notes") or ""),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            (ep_dir / "review.json").write_text(
                json.dumps(review, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return self._send_json(200, {"ok": True, "review": review})

    return ReviewHandler


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS), help="Directory containing teleop_ep_* folders.")
    p.add_argument("--inspect", default=None, help="Print quality report JSON for one episode directory and exit.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18600)
    p.add_argument("--open", action="store_true", help="Open browser automatically.")
    args = p.parse_args()

    if args.inspect:
        rep = inspect_episode(Path(args.inspect))
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    runs_dir = Path(args.runs_dir).resolve()
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_handler(runs_dir))
    url = "http://%s:%d/" % (args.host, int(args.port))
    print("[review] Serving %s at %s (Ctrl+C to stop)" % (runs_dir, url), flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
