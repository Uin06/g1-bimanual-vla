"""Local/OpenAI-compatible VLM visual-prompting agent for tabletop USB grasping.

Overlays a 0-1000 normalized coordinate grid onto the RGB image (MOKA/ReKep style),
queries Ollama (default http://127.0.0.1:11434/v1/chat/completions, qwen3-vl:4b),
and returns strictly validated JSON detections and post-grasp verification results.
"""

import base64
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests


def draw_grid_overlay(rgb_bgr: np.ndarray, step: int = 100) -> np.ndarray:
    """Draw a clean 0..1000 normalized coordinate grid onto a copy of rgb_bgr."""
    out = rgb_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.32, min(w, h) / 1400.0)

    for g in range(step, 1000, step):
        x = int(round(g * w / 1000.0))
        y = int(round(g * h / 1000.0))
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(out, (0, y), (w, y), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, str(g), (x + 2, 14), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, str(g), (x + 2, 14), font, scale, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, str(g), (3, y - 3), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, str(g), (3, y - 3), font, scale, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def extract_json_object(text: str) -> dict:
    """Robustly extract the first JSON object from a VLM response string."""
    cleaned = text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Remove any <think>...</think> reasoning block emitted by Qwen3 models
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in VLM output: {text[:300]!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Extracted JSON is not an object")
    return obj


def _clamp_pt_1000(pt, name: str) -> Tuple[float, float]:
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        raise ValueError(f"Invalid {name}: expected [x, y], got {pt!r}")
    x, y = float(pt[0]), float(pt[1])
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        raise ValueError(f"{name} out of [0, 1000]: ({x}, {y})")
    return x, y


def norm_to_pixel(pt_1000: Tuple[float, float], width: int, height: int) -> Tuple[float, float]:
    return (pt_1000[0] * width / 1000.0, pt_1000[1] * height / 1000.0)


def pixel_to_norm(px: Tuple[float, float], width: int, height: int) -> List[float]:
    return [
        round(float(np.clip(px[0] * 1000.0 / max(width, 1), 0.0, 1000.0)), 1),
        round(float(np.clip(px[1] * 1000.0 / max(height, 1), 0.0, 1000.0)), 1),
    ]


def _component_centroids(mask: np.ndarray, min_area: float, max_area: float) -> list:
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out.append((float(centroids[i][0]), float(centroids[i][1]), area))
    return out


def refine_target_pixels(
    rgb_bgr: np.ndarray,
    det: dict,
    side: str,
    target_desc: str,
) -> dict:
    """Sub-pixel OpenCV refinement on top of Qwen's coarse grounding box."""
    if not det.get("found"):
        return det
    out = dict(det)
    out["refined"] = False
    h, w = rgb_bgr.shape[:2]
    desc_l = (target_desc or "").lower()

    if "plug" in desc_l:
        # Refine USB-A plug: separate silver metal tip and black plastic grip (strip thin wire)
        px0, py0 = norm_to_pixel(tuple(det["pinch_1000"]), w, h)
        x1 = max(0, int(round(px0)) - 60)
        y1 = max(0, int(round(py0)) - 60)
        x2 = min(w, int(round(px0)) + 60)
        y2 = min(h, int(round(py0)) + 60)
        roi = rgb_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return out
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        silver_mask = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 125)).astype(np.uint8) * 255
        black_mask = (hsv[:, :, 2] < 75).astype(np.uint8) * 255
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kern)
        silver_mask = cv2.morphologyEx(silver_mask, cv2.MORPH_OPEN, kern)

        silvers = _component_centroids(silver_mask, 25.0, 900.0)
        blacks = _component_centroids(black_mask, 35.0, 1200.0)
        best = None
        for bx, by, ba in blacks:
            gbx, gby = bx + x1, by + y1
            for sx, sy, sa in silvers:
                gsx, gsy = sx + x1, sy + y1
                pair_d = float(np.hypot(gsx - gbx, gsy - gby))
                if 5.0 <= pair_d <= 40.0:
                    q_dist = float(np.hypot(gbx - px0, gby - py0))
                    score = pair_d + 0.35 * q_dist
                    if best is None or score < best[0]:
                        best = (score, (gbx, gby), (gsx, gsy), ba, sa)
        if best is not None:
            _, b_pt, s_pt, ba, sa = best
            out["pinch_1000"] = pixel_to_norm(b_pt, w, h)
            out["tip_1000"] = pixel_to_norm(s_pt, w, h)
            out["refined"] = True
            out["refine_info"] = f"usb_plug_pair(black_area={ba:.0f},silver_area={sa:.0f})"
        return out

    if "charger" in desc_l:
        bx1, by1, bx2, by2 = det["bbox_1000"]
        x1 = max(0, int(round(bx1 * w / 1000.0)) - 15)
        y1 = max(0, int(round(by1 * h / 1000.0)) - 15)
        x2 = min(w, int(round(bx2 * w / 1000.0)) + 15)
        y2 = min(h, int(round(by2 * h / 1000.0)) + 15)
        roi = rgb_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return out
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 175)).astype(np.uint8) * 255
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kern)
        cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            if area >= 300.0:
                M = cv2.moments(largest)
                if M["m00"] > 1e-3:
                    cx = float(M["m10"] / M["m00"]) + x1
                    cy = float(M["m01"] / M["m00"]) + y1
                    out["pinch_1000"] = pixel_to_norm((cx, cy), w, h)
                    out["refined"] = True
                    out["refine_info"] = f"white_charger_body(area={area:.0f})"
                    # Optional dark port slot inside white body mask
                    filled = np.zeros_like(white_mask)
                    cv2.drawContours(filled, [largest], -1, 255, thickness=-1)
                    dark_in = ((hsv[:, :, 2] < 110) & (filled > 0)).astype(np.uint8) * 255
                    slots = _component_centroids(dark_in, 8.0, 220.0)
                    if slots:
                        sx, sy, sa = max(slots, key=lambda c: c[2])
                        out["tip_1000"] = pixel_to_norm((sx + x1, sy + y1), w, h)
                        out["refine_info"] += f"+slot(area={sa:.0f})"
        return out

    return out


def validate_detection(raw_obj: dict) -> dict:
    found = bool(raw_obj.get("found", False))
    conf = float(raw_obj.get("confidence", 0.0))
    reason = str(raw_obj.get("reason", ""))
    bbox_raw = raw_obj.get("bbox_1000")
    pinch_raw = raw_obj.get("pinch_1000")
    tip_raw = raw_obj.get("tip_1000")
    if not found or bbox_raw is None or pinch_raw is None or tip_raw is None:
        return {
            "found": False,
            "bbox_1000": None,
            "pinch_1000": None,
            "tip_1000": None,
            "confidence": max(0.0, min(1.0, conf)),
            "reason": reason if not found else (reason or "missing bbox/pinch/tip"),
        }
    if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
        raise ValueError(f"Invalid bbox_1000: {bbox_raw!r}")
    bbox = [max(0.0, min(1000.0, float(v))) for v in bbox_raw]
    pinch = _clamp_pt_1000(pinch_raw, "pinch_1000")
    tip = _clamp_pt_1000(tip_raw, "tip_1000")
    return {
        "found": True,
        "bbox_1000": bbox,
        "pinch_1000": list(pinch),
        "tip_1000": list(tip),
        "confidence": max(0.0, min(1.0, conf)),
        "reason": reason,
    }


def save_debug_overlay(
    rgb_bgr: np.ndarray,
    det: dict,
    geom: Optional[dict],
    out_path: Path,
) -> Path:
    vis = draw_grid_overlay(rgb_bgr, step=100)
    h, w = vis.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    if det.get("found"):
        x1, y1, x2, y2 = det["bbox_1000"]
        p1 = (int(x1 * w / 1000), int(y1 * h / 1000))
        p2 = (int(x2 * w / 1000), int(y2 * h / 1000))
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)

        px, py = norm_to_pixel(tuple(det["pinch_1000"]), w, h)
        tx, ty = norm_to_pixel(tuple(det["tip_1000"]), w, h)
        cv2.arrowedLine(vis, (int(px), int(py)), (int(tx), int(ty)), (0, 128, 255), 2, tipLength=0.25)
        cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
        label = f"pinch conf={det['confidence']:.2f}"
        if geom:
            pt = geom["pos_torso"]
            label += f" torso=({pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f}) yaw={geom['yaw_deg']:.1f}d"
        cv2.putText(vis, label, (10, h - 14), font, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (10, h - 14), font, 0.52, (0, 255, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(vis, f"NOT FOUND: {det.get('reason','')[:60]}", (10, h - 14), font, 0.55, (0, 0, 255), 2)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    return out_path


class VlmAgent:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/api/chat",
        model: str = "qwen3-vl:4b-instruct",
        api_key: str = "ollama",
        timeout_s: float = 120.0,
    ):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _encode_jpg_b64(self, bgr: np.ndarray, quality: int = 88) -> str:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _chat_json(self, img_bgr: np.ndarray, prompt: str, max_tokens: int = 4096) -> Tuple[dict, str]:
        img_b64 = self._encode_jpg_b64(img_bgr)
        if self.base_url.rstrip("/").endswith("/api/chat"):
            payload = {
                "model": self.model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [img_b64],
                    }
                ],
            }
            resp = requests.post(self.base_url, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message", {}) or {}
            raw_text = msg.get("content") or msg.get("thinking") or ""
            return extract_json_object(raw_text), raw_text

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                }
            ],
        }
        resp = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        raw_text = msg.get("content") or msg.get("reasoning") or ""
        return extract_json_object(raw_text), raw_text

    def detect_target(self, rgb_bgr: np.ndarray, target_desc: str, side: str) -> Tuple[dict, str]:
        gridded = draw_grid_overlay(rgb_bgr, step=100)
        desc_l = target_desc.lower()
        is_usb_pair = any(k in desc_l for k in ("charger", "plug", "usb"))
        if is_usb_pair:
            if side == "left":
                hint = "Target is on the LEFT/CENTER side of the tabletop; ignore any black cable on the right."
            else:
                hint = (
                    "Target is the small BLACK plug with a silver metal connector at the end of the black cable "
                    "on the RIGHT side; completely ignore the white charger block."
                )
        else:
            hint = f"Locate the target on the {side.upper()} side of the tabletop."
        prompt = (
            f"You are a robot vision grounding assistant locating '{target_desc}' on a tabletop.\n"
            f"{hint}\n"
            "The image has a yellow 0-1000 normalized coordinate grid (x left->right, y top->bottom).\n"
            "Rules:\n"
            "1. bbox_1000=[x1,y1,x2,y2] must tightly enclose ONLY the specified target object.\n"
            "2. pinch_1000=[x,y] is the grasp point on the solid grip/body (NOT thin loose wire or bare metal tip).\n"
            "3. tip_1000=[x,y] points toward the connector port/tip direction.\n"
            "Return ONLY a single valid JSON object with NO extra text:\n"
            '{"found": true/false, "bbox_1000": [x1,y1,x2,y2], "pinch_1000": [x,y], "tip_1000": [x,y], "confidence": 0.0-1.0, "reason": "short string"}'
        )
        obj, raw = self._chat_json(gridded, prompt)
        return validate_detection(obj), raw

    def verify_grasp(
        self,
        rgb_bgr: np.ndarray,
        target_desc: str,
        side: str,
        hand_q: list,
        force_delta: Optional[list] = None,
    ) -> dict:
        # First check hard anti-empty heuristic from hand q (6 floats in [0,1]; smaller = more closed)
        idx = hand_q[3]
        thumb = hand_q[4]
        empty_suspect = idx < 0.08 and thumb < 0.08
        prompt = (
            f"Inspect this post-lift camera image. The robot tried to grasp '{target_desc}' "
            f"with its {side} five-finger hand (normalized q={ [round(x,3) for x in hand_q] }, "
            f"force_delta={force_delta}).\n"
            "Return ONLY valid JSON:\n"
            '{"grasped": true/false, "issue": "ok|empty|cable_only|slip|unclear", "reason": "short string"}'
        )
        obj, raw = self._chat_json(rgb_bgr, prompt, max_tokens=200)
        grasped = bool(obj.get("grasped", False)) and not empty_suspect
        issue = "empty" if empty_suspect else str(obj.get("issue", "unclear"))
        return {
            "grasped": grasped,
            "empty_suspect": empty_suspect,
            "issue": issue,
            "reason": str(obj.get("reason", "")),
            "raw": raw,
        }

    def estimate_alignment(
        self,
        rgb_bgr: np.ndarray,
        left_desc: str = "USB port opening on white charger in left hand",
        right_desc: str = "metal tip of black USB plug in right hand",
    ) -> dict:
        """Locate socket opening and plug tip in chest-view image for visual-servo alignment."""
        gridded = draw_grid_overlay(rgb_bgr, step=100)
        prompt = (
            "You are guiding a bimanual Unitree G1 to insert a USB plug into a USB socket.\n"
            f"1. Locate the {left_desc}: return socket_1000=[x,y].\n"
            f"2. Locate the {right_desc}: return plug_tip_1000=[x,y].\n"
            "The image has a yellow 0-1000 coordinate grid (x left->right, y top->bottom).\n"
            "Return ONLY a single valid JSON object:\n"
            '{"visible": true/false, "socket_1000": [x,y], "plug_tip_1000": [x,y], '
            '"aligned": true/false, "action": "move|push|retry|stop", "reason": "short string"}'
        )
        obj, raw = self._chat_json(gridded, prompt)
        visible = bool(obj.get("visible", False))
        socket_pt = None
        plug_pt = None
        if visible:
            try:
                socket_pt = list(_clamp_pt_1000(obj.get("socket_1000"), "socket_1000"))
                plug_pt = list(_clamp_pt_1000(obj.get("plug_tip_1000"), "plug_tip_1000"))
            except ValueError:
                visible = False
        return {
            "visible": visible,
            "socket_1000": socket_pt,
            "plug_tip_1000": plug_pt,
            "aligned": bool(obj.get("aligned", False)) if visible else False,
            "action": str(obj.get("action", "stop")),
            "reason": str(obj.get("reason", "")),
            "raw": raw,
        }

    def verify_inserted(self, rgb_bgr: np.ndarray) -> dict:
        """Check whether the USB plug is seated into the charger socket."""
        prompt = (
            "Inspect this camera image after a robot attempted to insert a black USB plug "
            "into a white charger's USB port.\n"
            "Return ONLY a single valid JSON object:\n"
            '{"inserted": true/false, "status": "seated|touching|missed|slipped|unclear", "reason": "short string"}'
        )
        obj, raw = self._chat_json(rgb_bgr, prompt)
        return {
            "inserted": bool(obj.get("inserted", False)),
            "status": str(obj.get("status", "unclear")),
            "reason": str(obj.get("reason", "")),
            "raw": raw,
        }
