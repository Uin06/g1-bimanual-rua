"""Pure-local 3D visual auto pre-align reset for G1 bimanual data collection.

Uses ONLY Follower D435i aligned RGB-D (OpenCV HSV segmentation + RANSAC charger
top-plane + 3D PCA on blue U-disk) + g1_kinematics IK + HeldEnvelopeChecker.
Zero Qwen / LLM / cloud dependency, zero USB wrist camera contention, never sends
/hand/cmd or /arm/release, and always ends with arm_hold().
"""

import argparse
import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import HeldEnvelopeChecker

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402
from env_map import load_env_map  # noqa: E402
from exo_teleop_win import (  # noqa: E402
    DEFAULT_ENV_MAP,
    READY_ARM_14,
    READY_OVER_HIGH_14,
    _move_leader_direct,
    _move_to_chest_ready,
)
from gateway_client import GatewayClient  # noqa: E402

DEFAULT_ANCHOR_PATH = SCRIPT_DIR / "outputs" / "prealign_anchor.json"
DEFAULT_DEBUG_DIR = SCRIPT_DIR / "outputs" / "runs" / "live_session"
FALLBACK_U_INS = np.array([-0.080, 0.9966, 0.020], dtype=float)
FALLBACK_U_INS /= float(np.linalg.norm(FALLBACK_U_INS))

# Fixed calibrated rigid plug position & coarse standoff aimpoint in 1280x720 right_wrist
PLUG_CENTER_PX = (1015.0, 600.0)
PLUG_EXCLUSION_RADIUS_PX = 42.0
TARGET_SLOT_PX = (965.0, 545.0)
WRIST_ROI_Y0F, WRIST_ROI_Y1F = 0.30, 0.99
WRIST_ROI_X0F, WRIST_ROI_X1F = 0.42, 0.99
WRIST_J_FALLBACK = np.array([[-7.0, 0.0], [0.0, +6.5]], dtype=float)

# Default plug-agnostic & color-agnostic Qwen3-VL grounding descriptions
DEFAULT_LEFT_OBJ_DESC = "the socket / charger / adapter block on the left"
DEFAULT_RIGHT_OBJ_DESC = "the plug / connector / dongle on the right"
DEFAULT_SLOT_DESC = "the recessed female port / socket opening on the target receptacle body on the left-center"


@dataclass
class PrealignConfig:
    target_gap_mm: float = 25.0
    max_coax_iters: int = 3
    target_coax_deg: float = 3.5
    rand_pos_mm: float = 0.0
    rand_ang_deg: float = 0.0
    speed: float = 0.16
    use_anchor: bool = True
    anchor_path: Path = DEFAULT_ANCHOR_PATH
    save_debug_dir: Optional[Path] = DEFAULT_DEBUG_DIR
    dry_run: bool = False
    seed: Optional[int] = None
    detector: str = "geom"
    qwen_model: str = "qwen3-vl:4b-instruct"
    qwen_url: str = "http://127.0.0.1:11434/api/chat"
    use_wrist_qwen: bool = True
    wrist_coarse_tol_px: float = 45.0
    wrist_max_iters: int = 6
    left_obj_desc: str = DEFAULT_LEFT_OBJ_DESC
    right_obj_desc: str = DEFAULT_RIGHT_OBJ_DESC
    slot_desc: str = DEFAULT_SLOT_DESC
    plug_center_px: Tuple[float, float] = PLUG_CENTER_PX
    plug_exclusion_radius_px: float = PLUG_EXCLUSION_RADIUS_PX
    target_slot_px: Tuple[float, float] = TARGET_SLOT_PX

    def __post_init__(self) -> None:
        self.target_gap_mm = float(np.clip(self.target_gap_mm, 15.0, 55.0))
        self.max_coax_iters = int(np.clip(self.max_coax_iters, 0, 5))
        self.target_coax_deg = float(np.clip(self.target_coax_deg, 1.5, 12.0))
        self.rand_pos_mm = float(np.clip(self.rand_pos_mm, 0.0, 25.0))
        self.rand_ang_deg = float(np.clip(self.rand_ang_deg, 0.0, 8.0))
        self.speed = float(np.clip(self.speed, 0.08, 0.25))
        self.anchor_path = Path(self.anchor_path)
        self.detector = str(self.detector).lower().strip()
        if self.detector not in ("geom", "qwen"):
            raise ValueError(f"Unsupported detector: {self.detector!r} (expected 'geom' or 'qwen')")
        self.wrist_coarse_tol_px = float(np.clip(self.wrist_coarse_tol_px, 20.0, 100.0))
        self.wrist_max_iters = int(np.clip(self.wrist_max_iters, 1, 7))
        self.left_obj_desc = str(self.left_obj_desc or "").strip() or DEFAULT_LEFT_OBJ_DESC
        self.right_obj_desc = str(self.right_obj_desc or "").strip() or DEFAULT_RIGHT_OBJ_DESC
        self.slot_desc = str(self.slot_desc or "").strip() or DEFAULT_SLOT_DESC
        self.plug_center_px = (float(self.plug_center_px[0]), float(self.plug_center_px[1]))
        self.plug_exclusion_radius_px = float(max(0.0, self.plug_exclusion_radius_px))
        self.target_slot_px = (float(self.target_slot_px[0]), float(self.target_slot_px[1]))
        if self.save_debug_dir is not None:
            self.save_debug_dir = Path(self.save_debug_dir)


SUPPORTED_MODES = ("geom", "qwen", "qwen-fast")


def config_from_mode(
    mode: str,
    *,
    gap_mm: float = 25.0,
    rand_pos_mm: float = 0.0,
    rand_ang_deg: float = 0.0,
    max_iters: int = 3,
    target_coax_deg: float = 3.5,
    speed: float = 0.16,
    anchor_path: Path = DEFAULT_ANCHOR_PATH,
    save_debug_dir: Optional[Path] = DEFAULT_DEBUG_DIR,
    dry_run: bool = False,
    seed: Optional[int] = None,
    use_wrist_qwen: bool = True,
    left_obj_desc: Optional[str] = None,
    right_obj_desc: Optional[str] = None,
    slot_desc: Optional[str] = None,
    plug_center_px: Tuple[float, float] = PLUG_CENTER_PX,
    plug_exclusion_radius_px: float = PLUG_EXCLUSION_RADIUS_PX,
    target_slot_px: Tuple[float, float] = TARGET_SLOT_PX,
) -> PrealignConfig:
    """Unified factory for selecting the pre-alignment strategy."""
    key = str(mode).lower().strip()
    if key == "geom":
        detector, use_anchor = "geom", True
    elif key == "qwen":
        detector, use_anchor = "qwen", False
    elif key == "qwen-fast":
        detector, use_anchor = "qwen", True
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected one of {SUPPORTED_MODES})")
    return PrealignConfig(
        target_gap_mm=gap_mm,
        max_coax_iters=max_iters,
        target_coax_deg=target_coax_deg,
        rand_pos_mm=rand_pos_mm,
        rand_ang_deg=rand_ang_deg,
        speed=speed,
        use_anchor=use_anchor,
        anchor_path=Path(anchor_path),
        save_debug_dir=save_debug_dir,
        dry_run=dry_run,
        seed=seed,
        detector=detector,
        use_wrist_qwen=use_wrist_qwen,
        left_obj_desc=left_obj_desc or DEFAULT_LEFT_OBJ_DESC,
        right_obj_desc=right_obj_desc or DEFAULT_RIGHT_OBJ_DESC,
        slot_desc=slot_desc or DEFAULT_SLOT_DESC,
        plug_center_px=plug_center_px,
        plug_exclusion_radius_px=plug_exclusion_radius_px,
        target_slot_px=target_slot_px,
    )


@dataclass
class PrealignResult:
    ok: bool
    status: str
    ang_coax_deg: Optional[float] = None
    gap_est_mm: Optional[float] = None
    q14_final: Optional[list] = None
    perturbation_mm: Optional[list] = None
    perturbation_deg: Optional[list] = None
    message: str = ""
    detector: str = "geom"
    wrist_qwen_log: Optional[list] = None


def _rotvec_to_mat(rv_rad: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(rv_rad))
    return np.eye(3) if n < 1e-9 else gk.axis_angle_to_rot(rv_rad / n, n)


def _rot_from_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    return _rotvec_to_mat(np.radians([rx, ry, rz]))


def _joint_margin(side: str, q7: np.ndarray) -> float:
    lo, hi = gk.joint_limits(side)
    return float(min(np.min(q7 - lo), np.min(hi - q7)))


def _solve_pinch_ik(
    side: str,
    p_pinch_target: np.ndarray,
    R_target: np.ndarray,
    q_init: np.ndarray,
    off: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    p_wrist_target = p_pinch_target - R_target @ off
    q_new, _ = gk.solve_ik(side, p_wrist_target, R_target, q_init=q_init)
    p_chk, R_chk = gk.forward_kinematics(side, q_new)[:2]
    pos_err_mm = float(np.linalg.norm(p_chk - p_wrist_target)) * 1000.0
    rot_err_deg = float(np.degrees(np.linalg.norm(gk.rot_to_rotvec(R_target.T @ R_chk))))
    margin = _joint_margin(side, q_new)
    return q_new, pos_err_mm, rot_err_deg, margin


def _pinch_pair(q14: np.ndarray, offL: np.ndarray, offR: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pL, RL = gk.forward_kinematics("left", q14[:7])[:2]
    pR, RR = gk.forward_kinematics("right", q14[7:])[:2]
    return pL + RL @ offL, RL, pR + RR @ offR, RR


def _compute_generic_facing_q14(
    anchor: Optional[dict],
    offL: np.ndarray,
    offR: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a symmetric unaligned facing pose (dX=0, dZ=0, dY=180mm).

    Uses ONLY the macro facing wrist orientations from anchor['q14'] (if available)
    and never copies the aligned (X, Y, Z) grasp offsets.
    """
    q_seed = np.asarray(anchor["q14"], dtype=float) if anchor is not None else np.asarray(READY_ARM_14, dtype=float)
    _, RL_face = gk.forward_kinematics("left", q_seed[:7])[:2]
    _, RR_face = gk.forward_kinematics("right", q_seed[7:])[:2]
    pL_face = np.array([0.330, 0.080, 0.150], dtype=float)
    pR_face = np.array([0.330, -0.100, 0.150], dtype=float)
    qL, *_ = _solve_pinch_ik("left", pL_face, RL_face, q_seed[:7], offL)
    qR, *_ = _solve_pinch_ik("right", pR_face, RR_face, q_seed[7:], offR)
    return np.concatenate([qL, qR]), RL_face, RR_face


def save_anchor(gw: GatewayClient, path: Path = DEFAULT_ANCHOR_PATH) -> dict:
    """Save current Follower arm_q as the reusable pre-align anchor."""
    st = gw.state()
    q = np.asarray(st["arm_q"], dtype=float)
    offL = gk.wrist_to_pinch("left")
    offR = gk.wrist_to_pinch("right")
    pL_p, _, pR_p, _ = _pinch_pair(q, offL, offR)
    rel_mm = (pR_p - pL_p) * 1000.0
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "q14": q.tolist(),
        "pL_pinch_m": pL_p.tolist(),
        "pR_pinch_m": pR_p.tolist(),
        "rel_pinch_mm": rel_mm.tolist(),
        "d_pinch_mm": float(np.linalg.norm(rel_mm)),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_anchor(path: Path = DEFAULT_ANCHOR_PATH) -> Optional[dict]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("q14"), list) and len(raw["q14"]) == 14:
            return raw
    except Exception:
        pass
    return None


def measure_coaxiality_3d(gw: GatewayClient, R_to: np.ndarray, seed: int = 0) -> Dict:
    """Measure camera-frame 3D coaxiality from D435i RGB-D (hand-eye pitch invariant)."""
    rgb, depth, intr, _ = gw.rgbd()
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr.get("ppx", intr.get("cx", rgb.shape[1] * 0.5)))
    cy = float(intr.get("ppy", intr.get("cy", rgb.shape[0] * 0.5)))
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)

    roi_y0, roi_y1 = 5, min(H, 300)
    roi_x0, roi_x1 = 80, min(W, 600)

    b_raw = np.zeros((H, W), np.uint8)
    b_raw[roi_y0:roi_y1, roi_x0:roi_x1] = (
        (hsv[roi_y0:roi_y1, roi_x0:roi_x1, 0] >= 95)
        & (hsv[roi_y0:roi_y1, roi_x0:roi_x1, 0] <= 135)
        & (hsv[roi_y0:roi_y1, roi_x0:roi_x1, 1] > 105)
        & (hsv[roi_y0:roi_y1, roi_x0:roi_x1, 2] > 45)
        & (depth[roi_y0:roi_y1, roi_x0:roi_x1] > 0.18)
        & (depth[roi_y0:roi_y1, roi_x0:roi_x1] < 0.65)
    ).astype(np.uint8) * 255
    n_b, lbl_b, stats_b, cent_b = cv2.connectedComponentsWithStats(b_raw, connectivity=8)
    if n_b <= 1:
        return {"ok": False, "error": "no_blue_usb_blob", "rgb": rgb, "depth": depth}
    best_b = 1 + int(np.argmax(stats_b[1:, cv2.CC_STAT_AREA]))
    b_area = int(stats_b[best_b, cv2.CC_STAT_AREA])
    b_cx = float(cent_b[best_b][0])
    if b_area < 400:
        return {"ok": False, "error": f"blue_usb_blob_too_small({b_area})", "rgb": rgb, "depth": depth}

    bmask = (lbl_b == best_b) & (depth > 0.18) & (depth < 0.65)
    ys_b, xs_b = np.where(bmask)
    zb = depth[ys_b, xs_b]
    pts_b = np.column_stack([(xs_b - cx) * zb / fx, (ys_b - cy) * zb / fy, zb])
    med_b = np.median(pts_b, axis=0)
    keep_b = np.linalg.norm(pts_b - med_b, axis=1) < 0.06
    pts_b, xs_b, ys_b = pts_b[keep_b], xs_b[keep_b], ys_b[keep_b]
    if len(pts_b) < 250:
        return {"ok": False, "error": f"too_few_blue_pts({len(pts_b)})", "rgb": rgb, "depth": depth}

    w_raw = np.zeros((H, W), np.uint8)
    wx0 = max(roi_x0, 140)
    wx1 = max(wx0 + 40, min(W, int(b_cx + 15)))
    w_raw[roi_y0:roi_y1, wx0:wx1] = (
        (hsv[roi_y0:roi_y1, wx0:wx1, 1] < 35)
        & (hsv[roi_y0:roi_y1, wx0:wx1, 2] > 195)
        & (depth[roi_y0:roi_y1, wx0:wx1] > 0.18)
        & (depth[roi_y0:roi_y1, wx0:wx1] < 0.60)
    ).astype(np.uint8) * 255
    w_clean = cv2.morphologyEx(w_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_w, lbl_w, stats_w, cent_w = cv2.connectedComponentsWithStats(w_clean, connectivity=8)
    if n_w <= 1:
        return {"ok": False, "error": "no_white_charger_blob", "rgb": rgb, "depth": depth}

    best_w = -1
    best_w_area = 0
    for cid in range(1, n_w):
        area = int(stats_w[cid, cv2.CC_STAT_AREA])
        if area < 800:
            continue
        if float(cent_w[cid][0]) > b_cx - 20:
            continue
        ys_c, xs_c = np.where(lbl_w == cid)
        zc_med = float(np.median(depth[ys_c, xs_c]))
        if abs(zc_med - float(med_b[2])) > 0.14:
            continue
        if area > best_w_area:
            best_w_area = area
            best_w = cid
    if best_w < 0:
        return {"ok": False, "error": "no_valid_white_charger_blob", "rgb": rgb, "depth": depth}

    ys_w, xs_w = np.where(lbl_w == best_w)
    zw = depth[ys_w, xs_w]
    pts_w = np.column_stack([(xs_w - cx) * zw / fx, (ys_w - cy) * zw / fy, zw])
    med_w = np.median(pts_w, axis=0)
    keep_w = np.linalg.norm(pts_w - med_w, axis=1) < 0.08
    pts_w, xs_w, ys_w = pts_w[keep_w], xs_w[keep_w], ys_w[keep_w]
    if len(pts_w) < 1500:
        return {"ok": False, "error": f"too_few_charger_pts({len(pts_w)})", "rgb": rgb, "depth": depth}

    rng = np.random.default_rng(seed)
    best_inl = None
    for _ in range(300):
        idx = rng.choice(len(pts_w), 3, replace=False)
        p0, p1, p2 = pts_w[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        inl = np.abs((pts_w - p0) @ n) < 0.003
        if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
            best_inl = inl
    if best_inl is None or int(best_inl.sum()) < 1500:
        n_inl = 0 if best_inl is None else int(best_inl.sum())
        return {"ok": False, "error": f"ransac_inliers_low({n_inl})", "rgb": rgb, "depth": depth}

    in_pts = pts_w[best_inl]
    in_xs, in_ys = xs_w[best_inl], ys_w[best_inl]
    _, s_w, vt_w = np.linalg.svd(in_pts - in_pts.mean(0), full_matrices=False)
    thick_std_mm = float(s_w[2] / math.sqrt(len(in_pts))) * 1000.0
    n_top_cam = vt_w[2]
    if (R_to @ n_top_cam)[2] < 0:
        n_top_cam = -n_top_cam
    if thick_std_mm >= 3.0:
        return {"ok": False, "error": f"ransac_thickness_high({thick_std_mm:.2f}mm)", "rgb": rgb, "depth": depth}

    in_mask = np.zeros((H, W), np.uint8)
    in_mask[in_ys, in_xs] = 255
    cnts, _ = cv2.findContours(in_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
    p_plane = in_pts.mean(0)

    def _ray_to_plane(u: float, v: float) -> np.ndarray:
        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
        return d * float(np.dot(p_plane, n_top_cam) / np.dot(d, n_top_cam))

    corners3d = np.array([_ray_to_plane(float(u), float(v)) for u, v in box])
    e0 = corners3d[1] - corners3d[0]
    e1 = corners3d[2] - corners3d[1]
    u0 = e0 / float(np.linalg.norm(e0))
    u1 = e1 / float(np.linalg.norm(e1))
    u_ins_cam = u0 if abs(float((R_to @ u0)[1])) > abs(float((R_to @ u1)[1])) else u1
    if float((R_to @ u_ins_cam)[1]) < 0:
        u_ins_cam = -u_ins_cam
    u_ins_torso = R_to @ u_ins_cam
    u_ins_torso /= float(np.linalg.norm(u_ins_torso))

    _, _, vt_b = np.linalg.svd(pts_b - pts_b.mean(0), full_matrices=False)
    v_usb_cam = vt_b[0].copy()
    if float((R_to @ v_usb_cam)[1]) < 0:
        v_usb_cam = -v_usb_cam
    v_usb_torso = R_to @ v_usb_cam
    v_usb_torso /= float(np.linalg.norm(v_usb_torso))

    cos_a = float(np.clip(np.dot(v_usb_cam, u_ins_cam), -1.0, 1.0))
    ang_coax_deg = float(np.degrees(np.arccos(cos_a)))
    rot_axis_cam = np.cross(v_usb_cam, u_ins_cam)
    sin_a = float(np.linalg.norm(rot_axis_cam))
    rot_vec_cam = np.zeros(3) if sin_a < 1e-7 else (rot_axis_cam / sin_a) * math.asin(float(np.clip(sin_a, -1.0, 1.0)))
    rot_vec_torso_deg = np.degrees(R_to @ rot_vec_cam)

    c_w_cam = in_pts.mean(0)
    c_b_cam = pts_b.mean(0)
    d_w_max = float(np.percentile((in_pts - c_w_cam) @ (-u_ins_cam), 98))
    d_b_min = float(np.percentile((pts_b - c_w_cam) @ (-u_ins_cam), 2))
    gap_est_mm = (d_b_min - d_w_max) * 1000.0 - 13.0

    _, _, v2b = np.linalg.svd(np.column_stack([xs_b - xs_b.mean(), ys_b - ys_b.mean()]))
    vb2 = v2b[0] if v2b[0][0] <= 0 else -v2b[0]
    _, _, v2w = np.linalg.svd(np.column_stack([in_xs - in_xs.mean(), in_ys - in_ys.mean()]))
    vw2 = v2w[0] if v2w[0][0] >= 0 else -v2w[0]

    dbg = rgb.copy()
    cv2.drawContours(dbg, [np.int32(box)], 0, (0, 255, 0), 2)
    pt_b = (int(xs_b.mean()), int(ys_b.mean()))
    pt_w = (int(in_xs.mean()), int(in_ys.mean()))
    cv2.line(dbg, pt_w, (int(pt_w[0] + 60 * vw2[0]), int(pt_w[1] + 60 * vw2[1])), (0, 255, 0), 2)
    cv2.line(dbg, pt_b, (int(pt_b[0] + 60 * vb2[0]), int(pt_b[1] + 60 * vb2[1])), (0, 165, 255), 2)
    cv2.putText(
        dbg,
        f"coax={ang_coax_deg:.1f}d gap~{gap_est_mm:.0f}mm inl={int(best_inl.sum())}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )

    return {
        "ok": True,
        "rgb": rgb,
        "dbg": dbg,
        "inliers": int(best_inl.sum()),
        "thick_std_mm": thick_std_mm,
        "u_ins_torso": u_ins_torso,
        "v_usb_torso": v_usb_torso,
        "c_w_cam": c_w_cam,
        "c_b_cam": c_b_cam,
        "ang_coax_deg": ang_coax_deg,
        "rot_vec_torso_deg": rot_vec_torso_deg,
        "gap_est_mm": gap_est_mm,
        "axis_valid": True,
    }


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", str(text).strip(), flags=re.DOTALL)
    if not m:
        return {}
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def _qwen_chat_json(bgr: np.ndarray, prompt: str, cfg: PrealignConfig, session: requests.Session, num_predict: int = 120) -> Tuple[dict, float, str]:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return {}, 0.0, "jpeg_encode_failed"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    t0 = time.perf_counter()
    try:
        r = session.post(
            cfg.qwen_url,
            json={
                "model": cfg.qwen_model,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": int(num_predict)},
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            },
            timeout=60,
        )
        dt = time.perf_counter() - t0
        raw = r.json().get("message", {}).get("content", "").strip()
        return _extract_json(raw), dt, raw
    except Exception as exc:
        return {}, time.perf_counter() - t0, f"error:{type(exc).__name__}:{exc}"


def validate_slot_bbox(
    raw,
    roi_x0: int,
    roi_y0: int,
    roi_w: int,
    roi_h: int,
    plug_center_px: Tuple[float, float] = PLUG_CENTER_PX,
    exclusion_radius_px: float = PLUG_EXCLUSION_RADIUS_PX,
) -> Tuple[Optional[Tuple[int, int, int, int]], str]:
    """Validate Qwen slot_bbox in full 1280x720 coords with strict plug-exclusion filter."""
    if not isinstance(raw, list) or len(raw) != 4:
        return None, "missing_or_invalid"
    try:
        x1n, y1n, x2n, y2n = [float(v) for v in raw]
    except Exception:
        return None, "non_numeric"
    if x2n <= x1n or y2n <= y1n:
        return None, "degenerate_box"
    x1 = int(round(roi_x0 + (x1n / 1000.0) * roi_w))
    y1 = int(round(roi_y0 + (y1n / 1000.0) * roi_h))
    x2 = int(round(roi_x0 + (x2n / 1000.0) * roi_w))
    y2 = int(round(roi_y0 + (y2n / 1000.0) * roi_h))
    bw, bh = x2 - x1, y2 - y1
    if not (14 <= bw <= 220 and 14 <= bh <= 240 and max(bw, bh) >= 28):
        return None, f"bad_size({bw}x{bh})"
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    dist_plug = math.hypot(cx - plug_center_px[0], cy - plug_center_px[1])
    if dist_plug < exclusion_radius_px:
        return None, f"inside_plug_exclusion(d={dist_plug:.1f}px)"
    return (x1, y1, x2, y2), "ok"


def query_qwen_slot_only(rw_bgr: np.ndarray, cfg: PrealignConfig, session: requests.Session) -> Dict:
    """Detect ONLY the recessed female socket opening (plug-agnostic, never ask Qwen for plug_tip!)."""
    H, W = rw_bgr.shape[:2]
    rx0, rx1 = int(W * WRIST_ROI_X0F), int(W * WRIST_ROI_X1F)
    ry0, ry1 = int(H * WRIST_ROI_Y0F), int(H * WRIST_ROI_Y1F)
    crop = rw_bgr[ry0:ry1, rx0:rx1]
    ch, cw = crop.shape[:2]
    prompt = (
        f"Find ONLY {cfg.slot_desc} in this close-up image.\n"
        "Strictly EXCLUDE the foreground male plug tip on the bottom-right, robot fingers, screws, and background wall outlets.\n"
        "Return JSON ONLY in normalized [0..1000] coords:\n"
        "{\"slot_bbox\": [x1,y1,x2,y2] or null}"
    )
    parsed, dt, raw = _qwen_chat_json(crop, prompt, cfg, session, num_predict=80)
    bbox, reason = validate_slot_bbox(
        parsed.get("slot_bbox"),
        rx0,
        ry0,
        cw,
        ch,
        plug_center_px=cfg.plug_center_px,
        exclusion_radius_px=cfg.plug_exclusion_radius_px,
    )
    slot_xy = None if bbox is None else ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
    return {
        "slot_bbox": bbox,
        "slot_xy": slot_xy,
        "reason": reason,
        "latency_s": dt,
        "raw_text": raw,
    }


def _draw_qwen_wrist_tile(
    rw_bgr: np.ndarray,
    det: Dict,
    title: str,
    subtitle: str,
    plug_center_px: Tuple[float, float] = PLUG_CENTER_PX,
    exclusion_radius_px: float = PLUG_EXCLUSION_RADIUS_PX,
    target_slot_px: Tuple[float, float] = TARGET_SLOT_PX,
) -> np.ndarray:
    H, W = rw_bgr.shape[:2]
    rx0, rx1 = int(W * WRIST_ROI_X0F), int(W * WRIST_ROI_X1F)
    ry0, ry1 = int(H * WRIST_ROI_Y0F), int(H * WRIST_ROI_Y1F)
    tile = rw_bgr[ry0:ry1, rx0:rx1].copy()

    def _sp(pt):
        return (int(round(pt[0] - rx0)), int(round(pt[1] - ry0)))

    # Draw fixed male-plug exclusion zone (orange circle) & coarse target crosshair (cyan)
    cv2.circle(tile, _sp(plug_center_px), int(exclusion_radius_px), (0, 165, 255), 2)
    cv2.putText(tile, "plug_excl", (_sp(plug_center_px)[0] - 32, _sp(plug_center_px)[1] + int(exclusion_radius_px) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
    cv2.drawMarker(tile, _sp(target_slot_px), (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(tile, "target", (_sp(target_slot_px)[0] + 10, _sp(target_slot_px)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1)

    if det["slot_bbox"] is not None:
        x1, y1, x2, y2 = det["slot_bbox"]
        cv2.rectangle(tile, (x1 - rx0, y1 - ry0), (x2 - rx0, y2 - ry0), (0, 255, 0), 2)
        cv2.circle(tile, _sp(det["slot_xy"]), 5, (0, 255, 0), -1)
        cv2.putText(tile, "slot", (x1 - rx0, max(66, y1 - ry0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.arrowedLine(tile, _sp(det["slot_xy"]), _sp(target_slot_px), (255, 255, 0), 2, tipLength=0.2)

    cv2.rectangle(tile, (0, 0), (tile.shape[1], 56), (20, 20, 20), -1)
    cv2.putText(tile, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(tile, subtitle, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
    return tile


def measure_coaxiality_3d_qwen(
    gw: GatewayClient,
    R_to: np.ndarray,
    cfg: PrealignConfig,
    session: requests.Session,
    seed: int = 0,
) -> Dict:
    """Color-agnostic 3D coaxiality using Qwen 2D semantic ROI boxes + D435i depth clusters."""
    rgb, depth, intr, _ = gw.rgbd()
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr.get("ppx", intr.get("cx", rgb.shape[1] * 0.5)))
    cy = float(intr.get("ppy", intr.get("cy", rgb.shape[0] * 0.5)))
    H, W = rgb.shape[:2]

    roi_y0, roi_y1 = 0, min(H, 300)
    roi_x0, roi_x1 = 80, min(W, 600)
    crop = rgb[roi_y0:roi_y1, roi_x0:roi_x1]
    ch, cw = crop.shape[:2]
    prompt = (
        "Locate ONLY the two handheld electronic objects (exclude robot arms, wrist cameras, and robot fingers):\n"
        f"1. \"left_obj_bbox\": {cfg.left_obj_desc}.\n"
        f"2. \"right_obj_bbox\": {cfg.right_obj_desc}.\n"
        "Return JSON ONLY in normalized [0..1000] coords: "
        "{\"left_obj_bbox\": [x1,y1,x2,y2], \"right_obj_bbox\": [x1,y1,x2,y2]}"
    )
    parsed, dt, raw = _qwen_chat_json(crop, prompt, cfg, session, num_predict=100)

    def _box_to_pts(raw_box, min_pts: int):
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            return None, None, None, None
        try:
            x1n, y1n, x2n, y2n = [float(v) for v in raw_box]
        except Exception:
            return None, None, None, None
        if x2n <= x1n or y2n <= y1n:
            return None, None, None, None
        x1 = max(roi_x0, int(round(roi_x0 + (x1n / 1000.0) * cw)))
        y1 = max(roi_y0, int(round(roi_y0 + (y1n / 1000.0) * ch)))
        x2 = min(roi_x1, int(round(roi_x0 + (x2n / 1000.0) * cw)))
        y2 = min(roi_y1, int(round(roi_y0 + (y2n / 1000.0) * ch)))
        if (x2 - x1) < 25 or (y2 - y1) < 20:
            return None, None, None, None
        d_sub = depth[y1:y2, x1:x2]
        ys, xs = np.where((d_sub > 0.18) & (d_sub < 0.60))
        if len(xs) < min_pts:
            return None, None, None, None
        xs = xs + x1
        ys = ys + y1
        z = depth[ys, xs]
        z_med = float(np.median(z))
        keep = np.abs(z - z_med) < 0.05
        xs, ys, z = xs[keep], ys[keep], z[keep]
        if len(xs) < min_pts:
            return None, None, None, None
        pts = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z])
        return pts, xs, ys, (x1, y1, x2, y2)

    pts_w, xs_w, ys_w, box_w = _box_to_pts(
        parsed.get("left_obj_bbox") or parsed.get("charger_bbox") or parsed.get("left_object_bbox"),
        1200,
    )
    pts_b, xs_b, ys_b, box_b = _box_to_pts(
        parsed.get("right_obj_bbox") or parsed.get("usb_bbox") or parsed.get("right_object_bbox"),
        250,
    )
    if pts_w is None or pts_b is None:
        return {"ok": False, "error": f"qwen_head_roi_missing(lat={dt:.2f}s)", "rgb": rgb, "depth": depth, "latency_s": dt, "raw": raw}

    rng = np.random.default_rng(seed)
    best_inl = None
    for _ in range(250):
        idx = rng.choice(len(pts_w), 3, replace=False)
        p0, p1, p2 = pts_w[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        inl = np.abs((pts_w - p0) @ n) < 0.0035
        if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
            best_inl = inl
    if best_inl is None or int(best_inl.sum()) < 1000:
        return {"ok": False, "error": "qwen_head_ransac_low", "rgb": rgb, "depth": depth, "latency_s": dt}

    in_pts = pts_w[best_inl]
    in_xs, in_ys = xs_w[best_inl], ys_w[best_inl]
    _, s_w, vt_w = np.linalg.svd(in_pts - in_pts.mean(0), full_matrices=False)
    thick_std_mm = float(s_w[2] / math.sqrt(len(in_pts))) * 1000.0
    n_top_cam = vt_w[2]
    if (R_to @ n_top_cam)[2] < 0:
        n_top_cam = -n_top_cam

    in_mask = np.zeros((H, W), np.uint8)
    in_mask[in_ys, in_xs] = 255
    cnts, _ = cv2.findContours(in_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
    p_plane = in_pts.mean(0)

    def _ray_to_plane(u: float, v: float) -> np.ndarray:
        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
        return d * float(np.dot(p_plane, n_top_cam) / np.dot(d, n_top_cam))

    corners3d = np.array([_ray_to_plane(float(u), float(v)) for u, v in box])
    e0 = corners3d[1] - corners3d[0]
    e1 = corners3d[2] - corners3d[1]
    u0 = e0 / float(np.linalg.norm(e0))
    u1 = e1 / float(np.linalg.norm(e1))
    u_ins_cam = u0 if abs(float((R_to @ u0)[1])) > abs(float((R_to @ u1)[1])) else u1
    if float((R_to @ u_ins_cam)[1]) < 0:
        u_ins_cam = -u_ins_cam
    u_ins_torso = R_to @ u_ins_cam
    u_ins_torso /= float(np.linalg.norm(u_ins_torso))

    _, _, vt_b = np.linalg.svd(pts_b - pts_b.mean(0), full_matrices=False)
    v_usb_cam = vt_b[0].copy()
    if float((R_to @ v_usb_cam)[1]) < 0:
        v_usb_cam = -v_usb_cam
    v_usb_torso = R_to @ v_usb_cam
    v_usb_torso /= float(np.linalg.norm(v_usb_torso))

    cos_a = float(np.clip(np.dot(v_usb_cam, u_ins_cam), -1.0, 1.0))
    ang_coax_deg = float(np.degrees(np.arccos(cos_a)))
    rot_axis_cam = np.cross(v_usb_cam, u_ins_cam)
    sin_a = float(np.linalg.norm(rot_axis_cam))
    rot_vec_cam = np.zeros(3) if sin_a < 1e-7 else (rot_axis_cam / sin_a) * math.asin(float(np.clip(sin_a, -1.0, 1.0)))
    rot_vec_torso_deg = np.degrees(R_to @ rot_vec_cam)

    c_w_cam = np.median(pts_w, axis=0)
    c_b_cam = np.median(pts_b, axis=0)
    axis_valid = (
        thick_std_mm < 2.2
        and abs(float(u_ins_torso[1])) >= 0.70
        and abs(float(v_usb_torso[1])) >= 0.70
        and ang_coax_deg <= 35.0
    )
    if not axis_valid:
        u_ins_torso = FALLBACK_U_INS.copy()
    u_ins_cam_fb = R_to.T @ FALLBACK_U_INS
    d_w_max = float(np.percentile((pts_w - c_w_cam) @ (-u_ins_cam_fb), 95))
    d_b_min = float(np.percentile((pts_b - c_w_cam) @ (-u_ins_cam_fb), 5))
    gap_est_mm = (d_b_min - d_w_max) * 1000.0 - 5.0

    dbg = rgb.copy()
    cv2.rectangle(dbg, (box_w[0], box_w[1]), (box_w[2], box_w[3]), (0, 255, 0), 2)
    cv2.rectangle(dbg, (box_b[0], box_b[1]), (box_b[2], box_b[3]), (0, 165, 255), 2)
    axis_tag = "OK" if axis_valid else "SKIP"
    cv2.putText(
        dbg,
        f"[QWEN] coax={ang_coax_deg:.1f}d axis={axis_tag} gap~{gap_est_mm:.0f}mm lat={dt:.2f}s",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
    )

    return {
        "ok": True,
        "rgb": rgb,
        "dbg": dbg,
        "inliers": int(best_inl.sum()),
        "thick_std_mm": thick_std_mm,
        "u_ins_torso": u_ins_torso,
        "v_usb_torso": v_usb_torso,
        "c_w_cam": c_w_cam,
        "c_b_cam": c_b_cam,
        "ang_coax_deg": ang_coax_deg,
        "rot_vec_torso_deg": rot_vec_torso_deg,
        "gap_est_mm": gap_est_mm,
        "axis_valid": bool(axis_valid),
        "latency_s": dt,
    }


def _grab_rw_from_pool(pool) -> Optional[np.ndarray]:
    if pool is None:
        return None
    rdr = pool.readers.get("right_wrist")
    if rdr is None:
        return None
    snap = rdr.latest_jpeg()
    if not snap:
        return None
    data = snap[0] if isinstance(snap, tuple) else snap
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def run_prealign(
    gw: GatewayClient,
    env_map: Optional[dict] = None,
    cfg: Optional[PrealignConfig] = None,
    get_right_wrist_bgr: Optional[Callable[[], Optional[np.ndarray]]] = None,
) -> PrealignResult:
    """Safely bring Follower G1 arms to a coaxially pre-aligned standoff pose."""
    cfg = cfg or PrealignConfig()
    if env_map is None and Path(DEFAULT_ENV_MAP).exists():
        env_map = load_env_map(Path(DEFAULT_ENV_MAP))
    tz = float(env_map["table_slab"]["z_top"]) if env_map is not None else 0.0
    checker = HeldEnvelopeChecker(env_map=env_map, env_map_path=DEFAULT_ENV_MAP, safety_margin=0.04)

    session = requests.Session()
    session.trust_env = False
    owned_pool = None
    if cfg.detector == "qwen" and cfg.use_wrist_qwen and get_right_wrist_bgr is None and not cfg.dry_run:
        from wrist_camera import PersistentWristPool

        owned_pool = PersistentWristPool(right_wrist="auto")
        get_right_wrist_bgr = lambda: _grab_rw_from_pool(owned_pool)
        time.sleep(0.8)

    def _measure_head(seed: int) -> Dict:
        if cfg.detector == "qwen":
            res_q = measure_coaxiality_3d_qwen(gw, R_to, cfg, session, seed=seed)
            if res_q.get("ok"):
                return res_q
            print(f"[prealign/qwen] head ROI fallback to geom ({res_q.get('error')})", flush=True)
        return measure_coaxiality_3d(gw, R_to, seed=seed)

    offL = gk.wrist_to_pinch("left")
    offR = gk.wrist_to_pinch("right")
    T_to = gk.torso_from_d435_optical()
    R_to = gk.rpy_to_rot(0.0, np.radians(11.0), 0.0) @ T_to[:3, :3]

    st0 = gw.state()
    if not st0.get("lowstate_valid"):
        return PrealignResult(False, "INVALID_STATE", message="Follower lowstate_valid is False")
    if (not cfg.dry_run) and (st0.get("motion_enabled") is False):
        return PrealignResult(False, "MOTION_DISABLED", message="Follower motion_enabled is False")

    frc = st0.get("hand_frc_raw") or {}
    print(f"[prealign] start grip L={frc.get('left')} R={frc.get('right')}", flush=True)

    def _safe_move(q_cur: np.ndarray, q_tgt: np.ndarray, label: str) -> bool:
        pLc, _, pRc, _ = _pinch_pair(q_cur, offL, offR)
        pLt, _, pRt, _ = _pinch_pair(q_tgt, offL, offR)
        d_cur = float(np.linalg.norm(pRc - pLc)) * 1000.0
        d_tgt = float(np.linalg.norm(pRt - pLt)) * 1000.0
        # Allow skipping self-collision check ONLY while backing apart to wider clearance
        relax_sc = (d_cur < 155.0 and d_tgt > d_cur + 5.0)
        seg = checker.check_segment_14(q_cur, q_tgt, step_rad=0.04, check_self_collision=(not relax_sc))
        if not seg.ok and not relax_sc:
            print(f"[prealign] BLOCKED {label}: {seg.reason}", flush=True)
            return False
        if not seg.ok:
            print(f"[prealign] BLOCKED {label} (env): {seg.reason}", flush=True)
            return False
        if cfg.dry_run:
            print(f"[prealign] DRY-RUN move {label} (clr={seg.min_clearance_m*1000:+.0f}mm, relax_sc={relax_sc})", flush=True)
            return True
        res = gw.arm_move(q_tgt.tolist(), speed=cfg.speed, timeout_s=20.0)
        if not res.get("ok"):
            print(f"[prealign] arm_move failed ({label}): {res}", flush=True)
            return False
        time.sleep(0.45)
        return True

    last_coax: Optional[Dict] = None
    pert_mm = [0.0, 0.0, 0.0]
    pert_deg = [0.0, 0.0]
    q_cur = np.asarray(st0["arm_q"], dtype=float)

    try:
        # ------------------------------------------------------------------
        # Stage A: Lift if down + optional move to verified anchor
        # ------------------------------------------------------------------
        pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)
        if (pL_p[0] < 0.22 or pR_p[0] < 0.22 or pL_p[2] < 0.05 or pR_p[2] < 0.05) and not cfg.dry_run:
            print("[prealign] Arms lowered -> lifting to chest-ready first (hands untouched)...", flush=True)
            if not _move_to_chest_ready(gw, tz, open_hands=False, env_map=env_map):
                return PrealignResult(False, "LIFT_FAILED", q14_final=q_cur.tolist(), message="Failed lifting to chest-ready")
            q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
            pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)

        anchor = load_anchor(cfg.anchor_path) if cfg.use_anchor else None
        if anchor is not None:
            q_anchor = np.asarray(anchor["q14"], dtype=float)
            if float(np.max(np.abs(q_cur - q_anchor))) > 0.03:
                moved = _safe_move(q_cur, q_anchor, "to_anchor")
                if not moved:
                    # Prefer high-clearance READY_OVER_HIGH_14 hop to avoid dipping into table / dual-arm proximity
                    q_oh = np.asarray(READY_OVER_HIGH_14, dtype=float)
                    chk_escape = HeldEnvelopeChecker(env_map=env_map, env_map_path=DEFAULT_ENV_MAP, safety_margin=0.03)
                    seg_oh_4 = checker.check_segment_14(q_cur, q_oh, step_rad=0.04, check_self_collision=True)
                    seg_oh_ok = seg_oh_4.ok or (
                        (not checker.check_dual_14(q_cur).ok)
                        and chk_escape.check_segment_14(q_cur, q_oh, step_rad=0.04, check_self_collision=True).ok
                    )
                    seg_anc = checker.check_segment_14(q_oh, q_anchor, step_rad=0.04, check_self_collision=True)
                    if seg_oh_ok and seg_anc.ok:
                        if cfg.dry_run:
                            print("[prealign] DRY-RUN 2-hop via READY_OVER_HIGH_14 -> anchor", flush=True)
                            moved = True
                        else:
                            r1 = gw.arm_move(q_oh.tolist(), speed=cfg.speed, timeout_s=20.0)
                            if r1.get("ok"):
                                time.sleep(0.35)
                                q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
                                moved = _safe_move(q_cur, q_anchor, "over_high_to_anchor")
                if not moved:
                    # Fallback: try backing right hand out -25 mm Y first, then re-try anchor
                    pR_back = pR_p + np.array([0.0, -0.025, 0.0])
                    qR_back, eRp, eRr, mR = _solve_pinch_ik("right", pR_back, RR, q_cur[7:], offR)
                    q_back = np.concatenate([q_cur[:7], qR_back])
                    if eRp < 2.0 and eRr < 1.5 and mR >= 0.04 and _safe_move(q_cur, q_back, "backout_for_anchor"):
                        q_cur = q_back if cfg.dry_run else np.asarray(gw.state()["arm_q"], dtype=float)
                        moved = _safe_move(q_cur, q_anchor, "to_anchor_retry")
                if moved:
                    q_cur = q_anchor.copy() if cfg.dry_run else np.asarray(gw.state()["arm_q"], dtype=float)
                else:
                    print("[prealign] WARN: anchor move blocked; continuing from current pose.", flush=True)
        else:
            anchor_rot = load_anchor(cfg.anchor_path)
            q_face, RL_face, _ = _compute_generic_facing_q14(anchor_rot, offL, offR)
            d_rotL_deg = float(np.degrees(np.linalg.norm(gk.rot_to_rotvec(RL.T @ RL_face))))
            if d_rotL_deg > 35.0:
                print(
                    f"[prealign] Starting from non-facing pose (dRotL={d_rotL_deg:.1f}d) -> moving via READY_OVER_HIGH_14 to generic unaligned facing pose (dX=0, dZ=0, dY=180mm)...",
                    flush=True,
                )
                q_oh = np.asarray(READY_OVER_HIGH_14, dtype=float)
                seg_oh = checker.check_segment_14(q_cur, q_oh, step_rad=0.04, check_self_collision=True)
                seg_fc = checker.check_segment_14(q_oh, q_face, step_rad=0.04, check_self_collision=True)
                if seg_oh.ok and seg_fc.ok:
                    if cfg.dry_run:
                        print(
                            f"[prealign] DRY-RUN 2-hop via READY_OVER_HIGH_14 ({seg_oh.min_clearance_m*1000:+.1f}mm) -> generic_facing ({seg_fc.min_clearance_m*1000:+.1f}mm)",
                            flush=True,
                        )
                        q_cur = q_face.copy()
                    else:
                        if _safe_move(q_cur, q_oh, "to_over_high_for_facing"):
                            q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
                            if _safe_move(q_cur, q_face, "over_high_to_generic_facing"):
                                q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
                            else:
                                return PrealignResult(False, "FACING_HOP2_FAILED", q14_final=q_cur.tolist(), message="Failed hop2 READY_OVER_HIGH_14 -> generic facing")
                        else:
                            return PrealignResult(False, "FACING_HOP1_FAILED", q14_final=q_cur.tolist(), message="Failed hop1 -> READY_OVER_HIGH_14")
                else:
                    return PrealignResult(
                        False,
                        "FACING_BLOCKED",
                        q14_final=q_cur.tolist(),
                        message=f"Blocked generic facing 2-hop: hop1={seg_oh.ok}({seg_oh.reason}) hop2={seg_fc.ok}({seg_fc.reason})",
                    )

        # ------------------------------------------------------------------
        # Stage B: 3D camera-frame coaxial refinement (skip for qwen to avoid noisy 2D-box PCA tilt)
        # ------------------------------------------------------------------
        if cfg.detector == "qwen":
            print("[prealign/qwen] Stage B PCA rotation skipped (using Stage C 3D centroid + Stage C2 wrist slot servo).", flush=True)
        else:
            for it in range(cfg.max_coax_iters):
                coax = _measure_head(seed=it)
                if not coax.get("ok"):
                    print(f"[prealign] coax it={it} skipped: {coax.get('error')}", flush=True)
                    break
                last_coax = coax
                ang = float(coax["ang_coax_deg"])
                if not coax.get("axis_valid", True) or ang > 35.0:
                    print(
                        f"[prealign] coax it={it}: axis_valid=False (ang={ang:.1f}d, std={coax['thick_std_mm']:.2f}mm); skipping noisy rotation.",
                        flush=True,
                    )
                    break
                if coax["inliers"] < 1800 or coax["thick_std_mm"] >= 2.2:
                    print(f"[prealign] coax it={it} noisy (inl={coax['inliers']}, std={coax['thick_std_mm']:.2f}mm); keeping pose.", flush=True)
                    break
                drv = np.asarray(coax["rot_vec_torso_deg"], dtype=float)
                print(f"[prealign] coax it={it}: ang={ang:.2f}d drv={np.round(drv,1)} gap~{coax['gap_est_mm']:.1f}mm", flush=True)
                if ang <= cfg.target_coax_deg or cfg.dry_run:
                    break

                drv_step = np.array([drv[0], 0.0, drv[2]], dtype=float) * 0.75
                mag = float(np.linalg.norm(drv_step))
                if mag > 10.0:
                    drv_step *= 10.0 / mag
                pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)
                applied = False
                for r_left in (0.5, 0.3, 0.7, 0.0, 1.0):
                    r_right = 1.0 - r_left
                    RL_n = _rotvec_to_mat(np.radians(-r_left * drv_step)) @ RL
                    RR_n = _rotvec_to_mat(np.radians(+r_right * drv_step)) @ RR
                    qL_n, eLp, eLr, mL = _solve_pinch_ik("left", pL_p, RL_n, q_cur[:7], offL)
                    qR_n, eRp, eRr, mR = _solve_pinch_ik("right", pR_p, RR_n, q_cur[7:], offR)
                    q_n = np.concatenate([qL_n, qR_n])
                    if eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5 and mL >= 0.06 and mR >= 0.06:
                        if _safe_move(q_cur, q_n, f"coax_it{it}"):
                            q_cur = q_n if cfg.dry_run else np.asarray(gw.state()["arm_q"], dtype=float)
                            applied = True
                            break
                if not applied:
                    break

        # ------------------------------------------------------------------
        # Stage C: Automatic gap & lateral centering along u_ins
        # ------------------------------------------------------------------
        n_stage_c = 2 if (cfg.detector == "qwen" and not cfg.use_anchor) else 1
        u_ins = FALLBACK_U_INS.copy()
        u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_ins)) * u_ins
        u_up /= float(np.linalg.norm(u_up))
        u_front = np.cross(u_up, u_ins)
        u_front /= float(np.linalg.norm(u_front))
        for sc in range(n_stage_c):
            if sc > 0 or last_coax is None or not last_coax.get("ok"):
                m0 = _measure_head(seed=20 + sc)
                if m0.get("ok"):
                    last_coax = m0
            if cfg.save_debug_dir is not None and not cfg.dry_run and last_coax is not None and last_coax.get("dbg") is not None:
                cfg.save_debug_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cfg.save_debug_dir / f"prealign_head_stageC_{sc}.jpg"), last_coax["dbg"])

            if (
                last_coax is not None
                and last_coax.get("ok")
                and last_coax.get("axis_valid", True)
                and last_coax["inliers"] >= 1800
                and last_coax["thick_std_mm"] < 2.2
            ):
                u_ins = last_coax["u_ins_torso"] / float(np.linalg.norm(last_coax["u_ins_torso"]))
            else:
                u_ins = FALLBACK_U_INS.copy()
            u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_ins)) * u_ins
            u_up /= float(np.linalg.norm(u_up))
            u_front = np.cross(u_up, u_ins)
            u_front /= float(np.linalg.norm(u_front))

            pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)
            moved_sc = False
            if last_coax is not None and last_coax.get("ok") and -30.0 <= float(last_coax["gap_est_mm"]) <= 120.0:
                delta_s_mm = float(np.clip(float(last_coax["gap_est_mm"]) - cfg.target_gap_mm, -45.0, 35.0))
                dc_tor = R_to @ (last_coax["c_b_cam"] - last_coax["c_w_cam"])
                df_mm = float(np.clip(-float(np.dot(dc_tor, u_front)) * 1000.0, -30.0, 30.0))
                dz_mm = float(np.clip(-float(np.dot(dc_tor, u_up)) * 1000.0, -45.0, 45.0)) if cfg.detector == "qwen" else 0.0
                if abs(delta_s_mm) > 2.5 or abs(df_mm) > 3.0 or abs(dz_mm) > 4.0:
                    split_z = (cfg.detector == "qwen" and abs(dz_mm) > 4.0)
                    dz_l_mm = -0.5 * dz_mm if split_z else 0.0
                    dz_r_mm = 0.5 * dz_mm if split_z else dz_mm
                    pL_t = pL_p + (dz_l_mm * u_up) / 1000.0 if split_z else pL_p.copy()
                    pR_t = pR_p + (delta_s_mm * u_ins + df_mm * u_front + dz_r_mm * u_up) / 1000.0
                    # HARD NO-CONTACT FLOOR: enforce >= 158 mm pinch-to-pinch Y separation
                    if (pL_t[1] - pR_t[1]) < 0.158:
                        pR_t[1] = pL_t[1] - 0.158
                    qL_t, eLp, eLr, mL = _solve_pinch_ik("left", pL_t, RL, q_cur[:7], offL)
                    qR_t, eRp, eRr, mR = _solve_pinch_ik("right", pR_t, RR, q_cur[7:], offR)
                    q_t = np.concatenate([qL_t, qR_t])
                    if eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5 and mL >= 0.05 and mR >= 0.05:
                        print(
                            f"[prealign] Stage C it={sc}: ds={delta_s_mm:+.1f}mm df={df_mm:+.1f}mm dz={dz_mm:+.1f}mm "
                            f"(L_dz={dz_l_mm:+.1f}mm R_dz={dz_r_mm:+.1f}mm) -> dY={(pL_t[1]-pR_t[1])*1000:.1f}mm",
                            flush=True,
                        )
                        if _safe_move(q_cur, q_t, f"gap_center_{sc}"):
                            q_cur = q_t if cfg.dry_run else np.asarray(gw.state()["arm_q"], dtype=float)
                            moved_sc = True
                    else:
                        print(
                            f"[prealign] Stage C it={sc} IK skipped (L={eLp:.2f}mm/{eLr:.2f}d/m{mL:.3f} R={eRp:.2f}mm/{eRr:.2f}d/m{mR:.3f})",
                            flush=True,
                        )
            if not moved_sc:
                break

        # ------------------------------------------------------------------
        # Stage C2: Anti-hallucination Qwen right-wrist coarse slot centering
        # ------------------------------------------------------------------
        wrist_qwen_log: List[Dict] = []
        qwen_tiles: List[np.ndarray] = []
        if cfg.detector == "qwen" and cfg.use_wrist_qwen and get_right_wrist_bgr is not None and not cfg.dry_run:
            cur_dx_mm, cur_dz_mm = 0.0, 0.0
            pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)
            pR_wbase = pR_p.copy()
            for wk in range(cfg.wrist_max_iters + 1):
                time.sleep(0.25)
                rw_img = get_right_wrist_bgr()
                if rw_img is None:
                    print(f"[prealign/qwen-rw it={wk}] no right_wrist frame", flush=True)
                    wrist_qwen_log.append({"iter": wk, "ok": False, "reason": "no_frame"})
                    break
                det = query_qwen_slot_only(rw_img, cfg, session)
                if det["slot_xy"] is None:
                    print(f"[prealign/qwen-rw it={wk}] rejected/null ({det['reason']}) lat={det['latency_s']:.2f}s raw={det['raw_text']}", flush=True)
                    tile = _draw_qwen_wrist_tile(
                        rw_img,
                        det,
                        f"QWEN RW {wk}: REJECT",
                        f"{det['reason']} lat={det['latency_s']:.2f}s",
                        plug_center_px=cfg.plug_center_px,
                        exclusion_radius_px=cfg.plug_exclusion_radius_px,
                        target_slot_px=cfg.target_slot_px,
                    )
                    qwen_tiles.append(tile)
                    wrist_qwen_log.append({"iter": wk, "ok": False, "reason": det["reason"], "latency_s": det["latency_s"], "raw": det["raw_text"]})
                    break
                sxy = np.asarray(det["slot_xy"], dtype=float)
                e_px = np.asarray(cfg.target_slot_px, dtype=float) - sxy
                err_norm = float(np.linalg.norm(e_px))
                step_dx, step_dz = 0.0, 0.0
                if err_norm <= cfg.wrist_coarse_tol_px:
                    sub = f"lat={det['latency_s']:.2f}s err={err_norm:.1f}px COARSE_OK cum=({cur_dx_mm:+.1f},{cur_dz_mm:+.1f})mm"
                    qwen_tiles.append(
                        _draw_qwen_wrist_tile(
                            rw_img,
                            det,
                            f"QWEN RW {wk} [OK]",
                            sub,
                            plug_center_px=cfg.plug_center_px,
                            exclusion_radius_px=cfg.plug_exclusion_radius_px,
                            target_slot_px=cfg.target_slot_px,
                        )
                    )
                    wrist_qwen_log.append({"iter": wk, "ok": True, "status": "COARSE_OK", "slot_bbox": det["slot_bbox"], "err_px": err_norm, "latency_s": det["latency_s"], "cum_dxz_mm": [cur_dx_mm, cur_dz_mm]})
                    print(f"[prealign/qwen-rw it={wk}] COARSE_OK! err={err_norm:.1f}px lat={det['latency_s']:.2f}s", flush=True)
                    break
                if wk < cfg.wrist_max_iters:
                    step_xz = 0.65 * np.linalg.solve(WRIST_J_FALLBACK, e_px)
                    step_dx = float(np.clip(step_xz[0], -12.0, 12.0))
                    step_dz = float(np.clip(step_xz[1], -10.0, 10.0))
                sub = f"lat={det['latency_s']:.2f}s err={err_norm:.1f}px step=({step_dx:+.1f},{step_dz:+.1f})mm cum=({cur_dx_mm:+.1f},{cur_dz_mm:+.1f})mm"
                qwen_tiles.append(
                    _draw_qwen_wrist_tile(
                        rw_img,
                        det,
                        f"QWEN RW {wk} (slot-only)",
                        sub,
                        plug_center_px=cfg.plug_center_px,
                        exclusion_radius_px=cfg.plug_exclusion_radius_px,
                        target_slot_px=cfg.target_slot_px,
                    )
                )
                wrist_qwen_log.append({"iter": wk, "ok": True, "slot_bbox": det["slot_bbox"], "err_px": err_norm, "e_xy": e_px.tolist(), "latency_s": det["latency_s"], "step_mm": [step_dx, step_dz], "cum_dxz_mm": [cur_dx_mm, cur_dz_mm]})
                print(f"[prealign/qwen-rw it={wk}] err={err_norm:.1f}px e=({e_px[0]:+.0f},{e_px[1]:+.0f}) lat={det['latency_s']:.2f}s -> step=({step_dx:+.1f},{step_dz:+.1f})mm", flush=True)
                if wk < cfg.wrist_max_iters:
                    pL_cur, RL_cur, pR_cur, RR_cur = _pinch_pair(q_cur, offL, offR)
                    d_vec = np.array([step_dx, 0.0, step_dz], dtype=float) / 1000.0
                    moved_w = False
                    last_ik_msg = ""
                    for r_right in (0.5, 1.0, 0.0):
                        r_left = 1.0 - r_right
                        pR_nxt = pR_cur + r_right * d_vec
                        pL_nxt = pL_cur - r_left * d_vec
                        qL_n, eLp, eLr, mL = _solve_pinch_ik("left", pL_nxt, RL_cur, q_cur[:7], offL)
                        qR_n, eRp, eRr, mR = _solve_pinch_ik("right", pR_nxt, RR_cur, q_cur[7:], offR)
                        last_ik_msg = f"rR={r_right:.1f} L=({eLp:.1f}mm,{eLr:.1f}d,m{mL:.3f}) R=({eRp:.1f}mm,{eRr:.1f}d,m{mR:.3f})"
                        if eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5 and mL >= 0.05 and mR >= 0.05:
                            q_n = np.concatenate([qL_n, qR_n])
                            if _safe_move(q_cur, q_n, f"qwen_rw_it{wk}_rR{r_right:.1f}"):
                                q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
                                cur_dx_mm += step_dx
                                cur_dz_mm += step_dz
                                moved_w = True
                                break
                    if not moved_w:
                        print(f"[prealign/qwen-rw it={wk}] move skipped/blocked ({last_ik_msg})", flush=True)
                        break

        # ------------------------------------------------------------------
        # Stage D: Optional Domain Randomization
        # ------------------------------------------------------------------
        if cfg.rand_pos_mm > 0.0 or cfg.rand_ang_deg > 0.0:
            rng = np.random.default_rng(cfg.seed)
            pL_p, RL, pR_p, RR = _pinch_pair(q_cur, offL, offR)
            applied_rand = False
            for _ in range(10):
                rf = float(rng.uniform(-cfg.rand_pos_mm, cfg.rand_pos_mm))
                ru = float(rng.uniform(-cfg.rand_pos_mm, cfg.rand_pos_mm))
                rs = float(rng.uniform(-cfg.rand_pos_mm, 0.0))  # only retract, never closer
                ryaw = float(rng.uniform(-cfg.rand_ang_deg, cfg.rand_ang_deg))
                rpit = float(rng.uniform(-cfg.rand_ang_deg, cfg.rand_ang_deg))
                d_rand = (rs * u_ins + rf * u_front + ru * u_up) / 1000.0
                RR_rand = _rot_from_deg(rpit, 0.0, ryaw) @ RR
                for r_right in (1.0, 0.5):
                    r_left = 1.0 - r_right
                    pR_rand = pR_p + r_right * d_rand
                    pL_rand = pL_p - r_left * d_rand
                    if (pL_rand[1] - pR_rand[1]) < 0.158:
                        pR_rand[1] = pL_rand[1] - 0.158
                    qL_r, eLp, eLr, mL = _solve_pinch_ik("left", pL_rand, RL, q_cur[:7], offL)
                    qR_r, eRp, eRr, mR = _solve_pinch_ik("right", pR_rand, RR_rand, q_cur[7:], offR)
                    q_r = np.concatenate([qL_r, qR_r])
                    if eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5 and mL >= 0.05 and mR >= 0.05 and _safe_move(q_cur, q_r, "domain_rand"):
                        q_cur = q_r if cfg.dry_run else np.asarray(gw.state()["arm_q"], dtype=float)
                        pert_mm = [round(rs, 2), round(rf, 2), round(ru, 2)]
                        pert_deg = [round(rpit, 2), round(ryaw, 2)]
                        print(
                            f"[prealign] domain rand applied: pos={pert_mm}mm ang={pert_deg}deg (split rR={r_right:.1f})",
                            flush=True,
                        )
                        applied_rand = True
                        break
                if applied_rand:
                    break
            if not applied_rand:
                print("[prealign] WARN: domain rand could not find feasible safe move in 10 trials.", flush=True)

        # ------------------------------------------------------------------
        # Stage E: Re-measure & snapshot
        # ------------------------------------------------------------------
        final_coax = _measure_head(seed=99)
        if not final_coax.get("ok"):
            final_coax = last_coax

        if cfg.save_debug_dir is not None and not cfg.dry_run:
            cfg.save_debug_dir.mkdir(parents=True, exist_ok=True)
            if final_coax is not None and final_coax.get("rgb") is not None:
                rgb = final_coax["rgb"]
                h, w = rgb.shape[:2]
                cv2.imwrite(str(cfg.save_debug_dir / "prealign_head_crop.jpg"), rgb[int(h * 0.02):int(h * 0.65), int(w * 0.18):int(w * 0.88)])
            if final_coax is not None and final_coax.get("dbg") is not None:
                cv2.imwrite(str(cfg.save_debug_dir / "prealign_head_dbg.jpg"), final_coax["dbg"])
            if qwen_tiles:
                cv2.imwrite(str(cfg.save_debug_dir / "prealign_qwen_strip.jpg"), cv2.hconcat(qwen_tiles))
            if get_right_wrist_bgr is not None:
                rw_end = get_right_wrist_bgr()
                if rw_end is not None:
                    cv2.imwrite(str(cfg.save_debug_dir / "prealign_rw.jpg"), rw_end)

        ang_f = float(final_coax["ang_coax_deg"]) if (final_coax and final_coax.get("ok")) else None
        gap_f = float(final_coax["gap_est_mm"]) if (final_coax and final_coax.get("ok")) else None
        res = PrealignResult(
            ok=True,
            status="DRY_RUN_OK" if cfg.dry_run else "PREALIGNED",
            ang_coax_deg=ang_f,
            gap_est_mm=gap_f,
            q14_final=q_cur.tolist(),
            perturbation_mm=pert_mm,
            perturbation_deg=pert_deg,
            detector=cfg.detector,
            wrist_qwen_log=wrist_qwen_log if wrist_qwen_log else None,
            message=f"[{cfg.detector}] coax={ang_f if ang_f is None else round(ang_f, 2)}deg gap={gap_f if gap_f is None else round(gap_f, 1)}mm",
        )
        if cfg.save_debug_dir is not None and not cfg.dry_run:
            st_end = gw.state()
            out_json = asdict(res)
            out_json["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            out_json["hand_frc_raw"] = st_end.get("hand_frc_raw")
            (cfg.save_debug_dir / "prealign_last.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
        print(f"[prealign] DONE: {res.status} | {res.message}", flush=True)
        return res
    finally:
        if owned_pool is not None:
            try:
                owned_pool.close()
            except Exception:
                pass
        session.close()
        if not cfg.dry_run:
            try:
                gw.arm_hold()
            except Exception:
                pass


def try_sync_leader_to_q14(
    q14_target: List[float],
    *,
    env_map: Optional[dict] = None,
    speed: float = 0.30,
    tol_rad: float = 0.025,
    leader_cfg_path: Optional[Path] = None,
    gateway_factory=GatewayClient,
) -> Optional[bool]:
    """Best-effort sync Leader G1 arms to Follower's exact final q14_target.

    Returns True/False if Leader was reachable & motion-enabled, or None if skipped.
    """
    cfg_path = Path(leader_cfg_path) if leader_cfg_path is not None else (ROOT_DIR / "g1_auto_grasp" / "leader_g1.json")
    if not cfg_path.is_file():
        print("[prealign] Leader offline/not configured -> skipped (Follower pre-aligned OK)", flush=True)
        return None
    try:
        lcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lh = str(lcfg.get("leader_host", "")).strip()
        lp = int(lcfg.get("leader_port", 18557))
        if not lh:
            print("[prealign] Leader offline/not configured -> skipped (Follower pre-aligned OK)", flush=True)
            return None
        lgw = gateway_factory(lh, lp, timeout_s=2.5)
    except Exception as exc:
        print(f"[prealign] Leader offline/not reachable ({exc}) -> skipped (Follower pre-aligned OK)", flush=True)
        return None
    try:
        st = lgw.state()
        if not st.get("lowstate_valid") or not st.get("motion_enabled"):
            print(
                f"[prealign] Leader offline/read-only (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')}) "
                f"-> skipped (Follower pre-aligned OK)",
                flush=True,
            )
            return None
        if env_map is None and Path(DEFAULT_ENV_MAP).exists():
            env_map = load_env_map(Path(DEFAULT_ENV_MAP))
        ok = bool(
            _move_leader_direct(
                lgw,
                list(q14_target),
                label="leader-prealign",
                speed=speed,
                env_map=env_map,
                tol_rad=tol_rad,
            )
        )
        st_after = lgw.state()
        if isinstance(st_after.get("arm_q"), list) and len(st_after["arm_q"]) == 14:
            max_diff_deg = (
                max(abs(float(a) - float(b)) for a, b in zip(st_after["arm_q"], q14_target)) * 180.0 / math.pi
            )
            print(f"[prealign] Leader synced to Follower (ok={ok}, max_diff={max_diff_deg:.2f} deg)", flush=True)
        else:
            print(f"[prealign] Leader synced to Follower (ok={ok})", flush=True)
        return ok
    except Exception as exc:
        print(f"[prealign] WARNING: Leader sync error ({exc})", flush=True)
        return False
    finally:
        if hasattr(lgw, "close"):
            lgw.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--gap-mm", type=float, default=25.0)
    p.add_argument("--max-iters", type=int, default=3)
    p.add_argument("--target-coax-deg", type=float, default=3.5)
    p.add_argument("--rand-pos-mm", type=float, default=0.0)
    p.add_argument("--rand-ang-deg", type=float, default=0.0)
    p.add_argument("--speed", type=float, default=0.16)
    p.add_argument("--no-anchor", action="store_true")
    p.add_argument("--anchor-path", default=str(DEFAULT_ANCHOR_PATH))
    p.add_argument("--save-anchor", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--mode", choices=SUPPORTED_MODES, default=None, help="Unified selector: geom | qwen | qwen-fast")
    p.add_argument("--interactive", action="store_true", help="Show interactive Chinese menu to choose pre-align mode & randomization.")
    p.add_argument("--detector", choices=("geom", "qwen"), default="geom")
    p.add_argument("--no-wrist-qwen", action="store_true")
    p.add_argument("--left-desc", default=None, help="Custom Qwen description for left-hand socket/receptacle object.")
    p.add_argument("--right-desc", default=None, help="Custom Qwen description for right-hand plug/connector object.")
    p.add_argument("--slot-desc", default=None, help="Custom Qwen description for recessed female slot opening.")
    p.add_argument("--follower-only", action="store_true", help="Skip automatic Leader G1 pose sync after pre-align.")
    args = p.parse_args()

    gw = GatewayClient(args.host, args.port, timeout_s=3.0)
    try:
        if args.save_anchor:
            saved = save_anchor(gw, Path(args.anchor_path))
            print(f"[prealign] SAVED anchor -> {args.anchor_path} | rel={np.round(saved['rel_pinch_mm'], 1)}mm")
            return 0
        sel_mode = args.mode
        rand_pos = args.rand_pos_mm
        rand_ang = args.rand_ang_deg
        left_desc = args.left_desc
        right_desc = args.right_desc
        slot_desc = args.slot_desc
        if args.interactive:
            print("=== G1 自动预对准方案选择 ===")
            print("  [1] geom      — 纯几何 3D 稳健版（~10-15s，同轴最优，推荐日常大批量数采）")
            print("  [2] qwen      — Qwen3-VL 自主视觉版（~35-40s，无对齐锚点，通用插头提示词）")
            print("  [3] qwen-fast — 锚点 + Qwen 右腕校验版（~15-20s）")
            raw_c = input("请选择方案 [1/2/3，默认 1]: ").strip() or "1"
            sel_mode = {"1": "geom", "2": "qwen", "3": "qwen-fast"}.get(raw_c, raw_c)
            if sel_mode not in SUPPORTED_MODES:
                print(f"无效选择: {raw_c!r}")
                return 2
            raw_rp = input("请输入随机位置扰动半径 mm（默认 12，0=关闭）: ").strip()
            rand_pos = float(raw_rp) if raw_rp else 12.0
            raw_ra = input("请输入随机角度扰动 deg（默认 4，0=关闭）: ").strip()
            rand_ang = float(raw_ra) if raw_ra else 4.0
            if sel_mode in ("qwen", "qwen-fast"):
                raw_ld = input("自定义左手插座描述（直接回车使用通用插头提示词）: ").strip()
                if raw_ld:
                    left_desc = raw_ld
                raw_rd = input("自定义右手插头描述（直接回车使用通用插头提示词）: ").strip()
                if raw_rd:
                    right_desc = raw_rd
                raw_sd = input("自定义右腕插口描述（直接回车使用通用插口提示词）: ").strip()
                if raw_sd:
                    slot_desc = raw_sd
        if sel_mode is not None:
            cfg = config_from_mode(
                sel_mode,
                gap_mm=args.gap_mm,
                max_iters=args.max_iters,
                target_coax_deg=args.target_coax_deg,
                rand_pos_mm=rand_pos,
                rand_ang_deg=rand_ang,
                speed=args.speed,
                anchor_path=Path(args.anchor_path),
                dry_run=args.dry_run,
                seed=args.seed,
                use_wrist_qwen=(not args.no_wrist_qwen),
                left_obj_desc=left_desc,
                right_obj_desc=right_desc,
                slot_desc=slot_desc,
            )
        else:
            cfg = PrealignConfig(
                target_gap_mm=args.gap_mm,
                max_coax_iters=args.max_iters,
                target_coax_deg=args.target_coax_deg,
                rand_pos_mm=rand_pos,
                rand_ang_deg=rand_ang,
                speed=args.speed,
                use_anchor=(not args.no_anchor),
                anchor_path=Path(args.anchor_path),
                dry_run=args.dry_run,
                seed=args.seed,
                detector=args.detector,
                use_wrist_qwen=(not args.no_wrist_qwen),
                left_obj_desc=left_desc or DEFAULT_LEFT_OBJ_DESC,
                right_obj_desc=right_desc or DEFAULT_RIGHT_OBJ_DESC,
                slot_desc=slot_desc or DEFAULT_SLOT_DESC,
            )
        res = run_prealign(gw, cfg=cfg)
        if not res.ok:
            return 1
        if (not args.dry_run) and (not args.follower_only) and isinstance(res.q14_final, list) and len(res.q14_final) == 14:
            ok_l = try_sync_leader_to_q14(res.q14_final)
            if ok_l is False:
                return 1
        return 0
    finally:
        gw.close()


if __name__ == "__main__":
    raise SystemExit(main())
