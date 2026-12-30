"""Stage 1: Closed-loop 3-axis coaxial + roll alignment for bimanual USB-A insertion.

Performs ONLY alignment to a safe visual standoff (~25-30 mm gap), saves all 3 camera
views + JSON telemetry under d:\\Antigravity\\g1_rua\\outputs\\runs\\live_session\\,
and locks arms via /arm/hold. Does NOT modify g1_auto_grasp or push into contact.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import SafeRobotBridge

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402

OUT_DIR = Path(r"d:\Antigravity\g1_rua\outputs\runs\live_session")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rot_from_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    rv = np.radians([rx, ry, rz])
    n = float(np.linalg.norm(rv))
    return np.eye(3) if n < 1e-9 else gk.axis_angle_to_rot(rv / n, n)


def rotvec_to_mat(rv_rad: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(rv_rad))
    return np.eye(3) if n < 1e-9 else gk.axis_angle_to_rot(rv_rad / n, n)


def joint_margin(side: str, q7: np.ndarray) -> float:
    lo, hi = gk.joint_limits(side)
    return float(min(np.min(q7 - lo), np.min(hi - q7)))


def solve_pinch_ik(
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
    margin = joint_margin(side, q_new)
    return q_new, pos_err_mm, rot_err_deg, margin


def wait_for_wrists(br: SafeRobotBridge, timeout_s: float = 4.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    t0 = time.time()
    lw = rw = None
    while time.time() - t0 < timeout_s:
        lw = br.latest_wrist_bgr("left_wrist")
        rw = br.latest_wrist_bgr("right_wrist")
        if lw is not None and rw is not None:
            return lw, rw
        time.sleep(0.1)
    return lw, rw


def get_fresh_wrist(br: SafeRobotBridge, view: str, delay_s: float = 0.25) -> Optional[np.ndarray]:
    time.sleep(delay_s)
    return br.latest_wrist_bgr(view)


def measure_coaxiality_3d(
    br: SafeRobotBridge,
    R_to: np.ndarray,
    seed: int = 0,
) -> Dict:
    """Measure camera-frame 3D coaxiality between white charger top-plane edge and blue U-disk PCA."""
    rgb, depth, intr, _ = br.rgbd()
    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["ppx"]), float(intr["ppy"])
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)

    # Dynamic ROI: search upper half of head_rgb (above tabletop center) where arms hold objects.
    roi_y0, roi_y1 = 5, min(H, 300)
    roi_x0, roi_x1 = 80, min(W, 600)

    # 1. Blue U-disk: largest connected saturated blue component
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
    bmask = (lbl_b == best_b) & (depth > 0.18) & (depth < 0.65)
    if b_area < 400:
        return {"ok": False, "error": f"blue_usb_blob_too_small({b_area})", "rgb": rgb, "depth": depth}

    # 2. White charger: largest bright low-saturation component to the LEFT of the blue U-disk
    w_raw = np.zeros((H, W), np.uint8)
    wx1 = max(roi_x0 + 40, min(W, int(b_cx + 15)))
    # Exclude robot forearm far left by requiring x >= 150
    wx0 = max(roi_x0, 140)
    w_raw[roi_y0:roi_y1, wx0:wx1] = (
        (hsv[roi_y0:roi_y1, wx0:wx1, 1] < 35)
        & (hsv[roi_y0:roi_y1, wx0:wx1, 2] > 195)
        & (depth[roi_y0:roi_y1, wx0:wx1] > 0.18)
        & (depth[roi_y0:roi_y1, wx0:wx1] < 0.60)
    ).astype(np.uint8) * 255
    # Slight opening to detach thin specular glints or finger bridges
    k3 = np.ones((3, 3), np.uint8)
    w_clean = cv2.morphologyEx(w_raw, cv2.MORPH_OPEN, k3)
    n_w, lbl_w, stats_w, cent_w = cv2.connectedComponentsWithStats(w_clean, connectivity=8)
    if n_w <= 1:
        return {"ok": False, "error": "no_white_charger_blob", "rgb": rgb, "depth": depth}
    # Pick largest component whose centroid is reasonably left of blue blob and close to blue blob depth
    ys_b, xs_b = np.where(bmask)
    zb = depth[ys_b, xs_b]
    pts_b = np.column_stack([(xs_b - cx) * zb / fx, (ys_b - cy) * zb / fy, zb])
    med_b = np.median(pts_b, axis=0)
    keep_b = np.linalg.norm(pts_b - med_b, axis=1) < 0.06
    pts_b = pts_b[keep_b]
    xs_b, ys_b = xs_b[keep_b], ys_b[keep_b]

    best_w = -1
    best_w_area = 0
    for cid in range(1, n_w):
        area = int(stats_w[cid, cv2.CC_STAT_AREA])
        if area < 800:
            continue
        cx_w = float(cent_w[cid][0])
        if cx_w > b_cx - 20:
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

    wmask = (lbl_w == best_w)
    ys_w, xs_w = np.where(wmask)
    zw = depth[ys_w, xs_w]
    pts_w = np.column_stack([(xs_w - cx) * zw / fx, (ys_w - cy) * zw / fy, zw])
    med_w = np.median(pts_w, axis=0)
    keep_w = np.linalg.norm(pts_w - med_w, axis=1) < 0.08
    pts_w, xs_w, ys_w = pts_w[keep_w], xs_w[keep_w], ys_w[keep_w]
    if len(pts_w) < 1500:
        return {"ok": False, "error": f"too_few_charger_pts({len(pts_w)})", "rgb": rgb, "depth": depth}

    # RANSAC fit charger top plane
    rng = np.random.default_rng(seed)
    best_inl = None
    for _ in range(350):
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
        return {
            "ok": False,
            "error": f"ransac_thickness_high({thick_std_mm:.2f}mm)",
            "rgb": rgb,
            "depth": depth,
            "inliers": int(best_inl.sum()),
        }

    # Fit minAreaRect to top-plane inlier pixels and back-project corners onto top plane
    in_mask = np.zeros((H, W), np.uint8)
    in_mask[in_ys, in_xs] = 255
    cnts, _ = cv2.findContours(in_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_top = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c_top)
    box = cv2.boxPoints(rect)
    p_plane = in_pts.mean(0)

    def ray_to_plane(u: float, v: float) -> np.ndarray:
        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
        t = float(np.dot(p_plane, n_top_cam) / np.dot(d, n_top_cam))
        return t * d

    corners3d = np.array([ray_to_plane(float(u), float(v)) for u, v in box])
    e0 = corners3d[1] - corners3d[0]
    e1 = corners3d[2] - corners3d[1]
    u0 = e0 / float(np.linalg.norm(e0))
    u1 = e1 / float(np.linalg.norm(e1))
    u_ins_cam = u0 if abs(float((R_to @ u0)[1])) > abs(float((R_to @ u1)[1])) else u1
    if float((R_to @ u_ins_cam)[1]) < 0:
        u_ins_cam = -u_ins_cam
    u_ins_torso = R_to @ u_ins_cam
    u_ins_torso = u_ins_torso / float(np.linalg.norm(u_ins_torso))

    # Blue U-disk 3D PCA major axis (pointing toward charger, +Y in torso)
    _, s_b, vt_b = np.linalg.svd(pts_b - pts_b.mean(0), full_matrices=False)
    v_usb_cam = vt_b[0].copy()
    if float((R_to @ v_usb_cam)[1]) < 0:
        v_usb_cam = -v_usb_cam
    v_usb_torso = R_to @ v_usb_cam
    v_usb_torso = v_usb_torso / float(np.linalg.norm(v_usb_torso))

    # Camera-frame coaxiality error (hand-eye invariant!)
    cos_a = float(np.clip(np.dot(v_usb_cam, u_ins_cam), -1.0, 1.0))
    ang_coax_deg = float(np.degrees(np.arccos(cos_a)))
    rot_axis_cam = np.cross(v_usb_cam, u_ins_cam)
    sin_a = float(np.linalg.norm(rot_axis_cam))
    if sin_a < 1e-7:
        rot_vec_cam = np.zeros(3, dtype=float)
    else:
        rot_vec_cam = (rot_axis_cam / sin_a) * math.asin(float(np.clip(sin_a, -1.0, 1.0)))
    rot_vec_torso_deg = np.degrees(R_to @ rot_vec_cam)

    # 2D image-plane angle difference in head_rgb
    _, _, v2b = np.linalg.svd(np.column_stack([xs_b - xs_b.mean(), ys_b - ys_b.mean()]))
    vb2 = v2b[0]
    if vb2[0] > 0:
        vb2 = -vb2
    ang2d_usb = float(np.degrees(np.arctan2(vb2[1], -vb2[0])))

    _, _, v2w = np.linalg.svd(np.column_stack([in_xs - in_xs.mean(), in_ys - in_ys.mean()]))
    vw2 = v2w[0]
    if vw2[0] < 0:
        vw2 = -vw2
    ang2d_chg = float(np.degrees(np.arctan2(vw2[1], vw2[0])))

    # Estimate air gap between leftmost blue tip and rightmost charger top-plane point along u_ins_cam
    # Note: silver plug protrudes ~12-15 mm past the blue body tip toward charger!
    c_w_cam = in_pts.mean(0)
    c_b_cam = pts_b.mean(0)
    # Signed distance along -u_ins_cam (from charger toward USB):
    d_w_max = float(np.percentile((in_pts - c_w_cam) @ (-u_ins_cam), 98))
    d_b_min = float(np.percentile((pts_b - c_w_cam) @ (-u_ins_cam), 2))
    blue_to_face_mm = (d_b_min - d_w_max) * 1000.0
    # Silver USB-A plug extends ~13 mm beyond the blue housing
    gap_est_mm = blue_to_face_mm - 13.0

    # Save debug overlay image
    dbg = rgb.copy()
    cv2.drawContours(dbg, [np.int32(box)], 0, (0, 255, 0), 2)
    pt_b = (int(xs_b.mean()), int(ys_b.mean()))
    pt_w = (int(in_xs.mean()), int(in_ys.mean()))
    cv2.line(dbg, pt_w, (int(pt_w[0] + 60 * vw2[0]), int(pt_w[1] + 60 * vw2[1])), (0, 255, 0), 2)
    cv2.line(dbg, pt_b, (int(pt_b[0] + 60 * vb2[0]), int(pt_b[1] + 60 * vb2[1])), (0, 165, 255), 2)
    cv2.putText(
        dbg,
        f"coax={ang_coax_deg:.1f}d drv={np.round(rot_vec_torso_deg,1)} gap~{gap_est_mm:.0f}mm",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )

    return {
        "ok": True,
        "rgb": rgb,
        "depth": depth,
        "dbg": dbg,
        "inliers": int(best_inl.sum()),
        "total_w": int(len(pts_w)),
        "thick_std_mm": thick_std_mm,
        "blue_pts": int(len(pts_b)),
        "u_ins_cam": u_ins_cam,
        "u_ins_torso": u_ins_torso,
        "v_usb_cam": v_usb_cam,
        "v_usb_torso": v_usb_torso,
        "n_top_cam": n_top_cam,
        "c_w_cam": c_w_cam,
        "c_b_cam": c_b_cam,
        "ang_coax_deg": ang_coax_deg,
        "rot_vec_torso_deg": rot_vec_torso_deg,
        "ang2d_usb_deg": ang2d_usb,
        "ang2d_chg_deg": ang2d_chg,
        "blue_to_face_mm": blue_to_face_mm,
        "gap_est_mm": gap_est_mm,
        "charger_px": [float(in_xs.mean()), float(in_ys.mean())],
        "usb_px": [float(xs_b.mean()), float(ys_b.mean())],
        "edge_lens_mm": [float(np.linalg.norm(e0) * 1000.0), float(np.linalg.norm(e1) * 1000.0)],
    }


def measure_rw_roll(rw_bgr: np.ndarray) -> Dict:
    """Measure dark USB-A slot long-axis angle and silver plug long-edge angle in right_wrist image.

    Returns angles in degrees CW from vertical downward ([0, +1]).
    """
    H, W = rw_bgr.shape[:2]
    hsv = cv2.cvtColor(rw_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(rw_bgr, cv2.COLOR_BGR2GRAY)

    # 1. White charger face contour (left/middle area, excluding far right blue U-disk area)
    wmask = np.zeros((H, W), np.uint8)
    x_hi = int(W * 0.72)
    y_hi = int(H * 0.85)
    wmask[10:y_hi, 10:x_hi] = (
        (hsv[10:y_hi, 10:x_hi, 1] < 40) & (hsv[10:y_hi, 10:x_hi, 2] > 165)
    ).astype(np.uint8) * 255
    k5 = np.ones((5, 5), np.uint8)
    wmask = cv2.morphologyEx(wmask, cv2.MORPH_CLOSE, k5)
    cnts, _ = cv2.findContours(wmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"ok": False, "error": "no_white_charger_face_in_rw"}
    c_face = max(cnts, key=cv2.contourArea)
    face_area = float(cv2.contourArea(c_face))
    if face_area < 4000:
        return {"ok": False, "error": f"white_face_too_small({face_area:.0f})"}

    # Fill interior of white face contour to locate dark USB-A slot inside it!
    face_fill = np.zeros((H, W), np.uint8)
    cv2.drawContours(face_fill, [c_face], -1, 255, thickness=-1)
    # Erode slightly to avoid outer boundary dark edges
    face_inner = cv2.erode(face_fill, np.ones((15, 15), np.uint8), iterations=1)
    slot_cand = ((face_inner > 0) & (gray < 115)).astype(np.uint8) * 255
    n_s, lbl_s, stats_s, _ = cv2.connectedComponentsWithStats(slot_cand, connectivity=8)
    if n_s <= 1:
        return {"ok": False, "error": "no_dark_slot_inside_face", "face_area": face_area}
    # Pick largest dark blob inside face
    best_s = 1 + int(np.argmax(stats_s[1:, cv2.CC_STAT_AREA]))
    slot_area = int(stats_s[best_s, cv2.CC_STAT_AREA])
    if slot_area < 300:
        return {"ok": False, "error": f"dark_slot_too_small({slot_area})", "face_area": face_area}

    ys_s, xs_s = np.where(lbl_s == best_s)
    pts_s = np.column_stack([xs_s, ys_s]).astype(float)
    mean_s = pts_s.mean(axis=0)
    vals_s, vecs_s = np.linalg.eigh(np.cov((pts_s - mean_s).T))
    v_s = vecs_s[:, -1]
    if v_s[1] < 0:
        v_s = -v_s
    slot_ang = float(np.degrees(np.arctan2(-v_s[0], v_s[1])))
    aspect = float(math.sqrt(max(vals_s[-1], 1e-6) / max(vals_s[0], 1e-6)))

    # 2. Silver plug long edge in the lower-right foreground (calibrated region relative to frame size)
    # Plug is mounted rigidly relative to right wrist camera!
    # In 1280x720 right_wrist frame, plug occupies roughly x in [0.46..0.75]*W, y in [0.45..0.95]*H
    px0, px1 = int(W * 0.45), int(W * 0.78)
    py0, py1 = int(H * 0.45), int(H * 0.96)
    plug_roi = rw_bgr[py0:py1, px0:px1]
    # Plug metal is low saturation, mid-brightness grey; find blue housing boundary as reference
    edges = cv2.Canny(cv2.cvtColor(plug_roi, cv2.COLOR_BGR2GRAY), 45, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 30, minLineLength=45, maxLineGap=10)
    plug_ang = None
    best_len = 0.0
    plug_line = None
    if lines is not None:
        cands = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            L = math.hypot(dx, dy)
            if abs(dy) > abs(dx):
                if dy < 0:
                    dx, dy = -dx, -dy
                ang = float(np.degrees(np.arctan2(-dx, dy)))
                if abs(ang) < 48.0:
                    cands.append((L, ang, (int(x1 + px0), int(y1 + py0), int(x2 + px0), int(y2 + py0))))
        if cands:
            cands.sort(reverse=True)
            best_len, plug_ang, plug_line = cands[0]

    # Check whether purple tint is present inside the dark slot (confirms it's the USB-A slot!)
    s_hsv = hsv[lbl_s == best_s]
    purple_frac = float(np.mean((s_hsv[:, 0] >= 115) & (s_hsv[:, 0] <= 165) & (s_hsv[:, 1] > 28)))

    return {
        "ok": True,
        "face_area": face_area,
        "slot_area": slot_area,
        "slot_center_px": [float(mean_s[0]), float(mean_s[1])],
        "slot_ang_deg": slot_ang,
        "slot_aspect": aspect,
        "purple_frac": purple_frac,
        "plug_ang_deg": plug_ang,
        "plug_line_len": best_len,
        "plug_line": plug_line,
        "slot_bbox": [int(stats_s[best_s, cv2.CC_STAT_LEFT]), int(stats_s[best_s, cv2.CC_STAT_TOP]),
                      int(stats_s[best_s, cv2.CC_STAT_WIDTH]), int(stats_s[best_s, cv2.CC_STAT_HEIGHT])],
        "roll_err_deg": None if plug_ang is None else float(slot_ang - plug_ang),
    }


def save_views(br: SafeRobotBridge, prefix: str, coax: Optional[Dict] = None, rw_info: Optional[Dict] = None) -> None:
    rgb, depth, _, _ = br.rgbd()
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head.jpg"), rgb)
    h, w = rgb.shape[:2]
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head_crop.jpg"), rgb[int(h * 0.02):int(h * 0.65), int(w * 0.18):int(w * 0.88)])
    if coax is not None and "dbg" in coax:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_head_dbg.jpg"), coax["dbg"])
    lw = get_fresh_wrist(br, "left_wrist", 0.15)
    rw = get_fresh_wrist(br, "right_wrist", 0.15)
    if lw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_lw.jpg"), lw)
    if rw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_rw.jpg"), rw)
        rh, rw_w = rw.shape[:2]
        rw_crop = rw[int(rh * 0.10):int(rh * 0.98), int(rw_w * 0.25):int(rw_w * 0.92)].copy()
        if rw_info is not None and rw_info.get("ok"):
            ox, oy = int(rw_w * 0.25), int(rh * 0.10)
            sx, sy = int(rw_info["slot_center_px"][0]) - ox, int(rw_info["slot_center_px"][1]) - oy
            cv2.circle(rw_crop, (sx, sy), 6, (255, 0, 255), 2)
            txt = f"slot={rw_info['slot_ang_deg']:+.1f}d plug={rw_info['plug_ang_deg']}d pfrac={rw_info['purple_frac']:.2f}"
            cv2.putText(rw_crop, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if rw_info.get("plug_line") is not None:
                x1, y1, x2, y2 = rw_info["plug_line"]
                cv2.line(rw_crop, (x1 - ox, y1 - oy), (x2 - ox, y2 - oy), (0, 165, 255), 2)
        cv2.imwrite(str(OUT_DIR / f"{prefix}_rw_crop.jpg"), rw_crop)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-initial-split", action="store_true", help="Skip the hardcoded initial yaw/pitch split (already applied)")
    parser.add_argument("--pre-shift-mm", type=str, default="", help="Optional dx,dy,dz mm shift applied to both hands before coaxial refinement")
    args = parser.parse_args()

    offL = gk.wrist_to_pinch("left")
    offR = gk.wrist_to_pinch("right")
    T_to = gk.torso_from_d435_optical()
    R_to = gk.rpy_to_rot(0.0, np.radians(11.0), 0.0) @ T_to[:3, :3]

    with SafeRobotBridge(host="192.168.123.164", port=18556, enable_wrist_cameras=True) as br:
        st = br.state()
        assert st.get("motion_enabled") is True, f"motion_enabled is {st.get('motion_enabled')}"
        assert st.get("lowstate_valid") is True, f"lowstate_valid is {st.get('lowstate_valid')}"
        l_frc = st["hand_frc_raw"]["left"]
        r_frc = st["hand_frc_raw"]["right"]
        print(f"[PRE] L_frc={l_frc} R_frc={r_frc}")
        assert r_frc[3] >= 700, f"Right index grip too low: {r_frc[3]}"
        assert l_frc[3] >= 500, f"Left index grip too low: {l_frc[3]}"

        lw0, rw0 = wait_for_wrists(br, timeout_s=5.0)
        print(f"[PRE] Wrist cams: left={'OK '+str(lw0.shape) if lw0 is not None else 'NONE'}, right={'OK '+str(rw0.shape) if rw0 is not None else 'NONE'}")

        q0 = np.asarray(st["arm_q"], dtype=float)
        pL0, RL0 = gk.forward_kinematics("left", q0[:7])[:2]
        pR0, RR0 = gk.forward_kinematics("right", q0[7:])[:2]
        pL_pinch0 = pL0 + RL0 @ offL
        pR_pinch0 = pR0 + RR0 @ offR
        print(f"[PRE] pL_pinch={np.round(pL_pinch0*1000,1)} pR_pinch={np.round(pR_pinch0*1000,1)} d={np.linalg.norm(pR_pinch0-pL_pinch0)*1000:.1f}mm")

        # ------------------------------------------------------------------
        # Step 1.2: Initial dual-arm shift + yaw/pitch split (or optional pre-shift)
        # ------------------------------------------------------------------
        if args.skip_initial_split:
            if args.pre_shift_mm.strip():
                vals = [float(x) for x in args.pre_shift_mm.split(",")]
                shift = np.array(vals, dtype=float) / 1000.0
                qL_1, eLp, eLr, mL = solve_pinch_ik("left", pL_pinch0 + shift, RL0, q0[:7], offL)
                qR_1, eRp, eRr, mR = solve_pinch_ik("right", pR_pinch0 + shift, RR0, q0[7:], offR)
                print(f"[PRESHIFT {vals}mm] L_err=({eLp:.2f}mm,{eLr:.2f}d,m={mL:.3f}) R_err=({eRp:.2f}mm,{eRr:.2f}d,m={mR:.3f})")
                assert eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5, "Pre-shift IK accuracy failed"
                assert mL > 0.05 and mR > 0.05, f"Pre-shift joint margin too low: mL={mL:.3f}, mR={mR:.3f}"
                q14_1 = np.concatenate([qL_1, qR_1])
                seg = br.checker.check_segment_14(q0, q14_1, check_self_collision=True)
                print(f"[PRESHIFT] segment check: {seg}")
                assert seg.ok, f"Pre-shift segment unsafe: {seg}"
                br.safe_arm_move(q14_1, speed=0.14)
                time.sleep(0.6)
        else:
            shift = np.array([+0.065, -0.040, +0.015], dtype=float)
            RL_1 = rot_from_deg(+2.6, 0.0, +10.0) @ RL0
            RR_1 = rot_from_deg(-2.6, 0.0, -12.2) @ RR0
            qL_1, eLp, eLr, mL = solve_pinch_ik("left", pL_pinch0 + shift, RL_1, q0[:7], offL)
            qR_1, eRp, eRr, mR = solve_pinch_ik("right", pR_pinch0 + shift, RR_1, q0[7:], offR)
            print(f"[SHIFT] L_err=({eLp:.2f}mm,{eLr:.2f}d,m={mL:.3f}) R_err=({eRp:.2f}mm,{eRr:.2f}d,m={mR:.3f})")
            assert eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5, "Initial IK accuracy failed"
            assert mL > 0.05 and mR > 0.05, f"Initial joint margin too low: mL={mL:.3f}, mR={mR:.3f}"
            q14_1 = np.concatenate([qL_1, qR_1])
            seg = br.checker.check_segment_14(q0, q14_1, check_self_collision=True)
            print(f"[SHIFT] segment check: {seg}")
            assert seg.ok, f"Initial segment unsafe: {seg}"
            br.safe_arm_move(q14_1, speed=0.14)
            time.sleep(0.6)

        # ------------------------------------------------------------------
        # Step 1.3: Closed-loop 3D coaxiality refinement (up to 3 iters)
        # ------------------------------------------------------------------
        coax_history = []
        last_coax = None
        for it in range(4):
            coax = measure_coaxiality_3d(br, R_to, seed=it)
            if not coax["ok"]:
                print(f"[COAX it={it}] FAILED: {coax['error']}")
                save_views(br, f"coax_fail_{it}")
                coax_history.append({"iter": it, "ok": False, "error": coax["error"]})
                break
            last_coax = coax
            ang = coax["ang_coax_deg"]
            drv = coax["rot_vec_torso_deg"]
            print(
                f"[COAX it={it}] ang={ang:.2f}d drv={np.round(drv,1)} "
                f"inliers={coax['inliers']} thick={coax['thick_std_mm']:.2f}mm blue={coax['blue_pts']} "
                f"u_ins={np.round(coax['u_ins_torso'],3)} v_usb={np.round(coax['v_usb_torso'],3)} "
                f"gap~{coax['gap_est_mm']:.1f}mm"
            )
            coax_history.append({
                "iter": it,
                "ok": True,
                "ang_coax_deg": ang,
                "rot_vec_torso_deg": drv.tolist(),
                "u_ins_torso": coax["u_ins_torso"].tolist(),
                "v_usb_torso": coax["v_usb_torso"].tolist(),
                "gap_est_mm": coax["gap_est_mm"],
                "inliers": coax["inliers"],
                "thick_std_mm": coax["thick_std_mm"],
            })
            if ang <= 2.5 or it == 3:
                break

            # Compute damped rotation increment (zero out ry roll component here)
            drv_step = np.array([drv[0], 0.0, drv[2]], dtype=float) * 0.80
            mag = float(np.linalg.norm(drv_step))
            if mag > 10.0:
                drv_step *= 10.0 / mag

            st = br.state()
            q_cur = np.asarray(st["arm_q"], dtype=float)
            pL_c, RL_c = gk.forward_kinematics("left", q_cur[:7])[:2]
            pR_c, RR_c = gk.forward_kinematics("right", q_cur[7:])[:2]
            pL_pc = pL_c + RL_c @ offL
            pR_pc = pR_c + RR_c @ offR

            # Try 50/50 split; shift to 30/70 or 70/30 if a joint margin gets tight
            applied = False
            for r_left in (0.5, 0.3, 0.7, 0.0, 1.0):
                r_right = 1.0 - r_left
                RL_n = rotvec_to_mat(np.radians(-r_left * drv_step)) @ RL_c
                RR_n = rotvec_to_mat(np.radians(+r_right * drv_step)) @ RR_c
                qL_n, eLp, eLr, mL_n = solve_pinch_ik("left", pL_pc, RL_n, q_cur[:7], offL)
                qR_n, eRp, eRr, mR_n = solve_pinch_ik("right", pR_pc, RR_n, q_cur[7:], offR)
                q14_n = np.concatenate([qL_n, qR_n])
                if eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5 and mL_n >= 0.06 and mR_n >= 0.06:
                    seg_n = br.checker.check_segment_14(q_cur, q14_n, check_self_collision=True)
                    if seg_n.ok:
                        print(f"  -> apply split L/R={r_left:.1f}/{r_right:.1f} drv_step={np.round(drv_step,1)}d (mL={mL_n:.3f},mR={mR_n:.3f},clr={seg_n.min_clearance_m*1000:+.0f}mm)")
                        br.safe_arm_move(q14_n, speed=0.12)
                        time.sleep(0.6)
                        applied = True
                        break
            if not applied:
                print(f"[COAX it={it}] WARN: no collision-free split found for drv_step={np.round(drv_step,1)}")
                break

        if last_coax is None or not last_coax.get("ok"):
            br.safe_arm_hold()
            print("[ABORT] measure_coaxiality_3d failed; holding arms safely.")
            return 2

        # ------------------------------------------------------------------
        # Step 1.4: Define live orthonormal basis and move to centered standoff
        # ------------------------------------------------------------------
        u_ins = last_coax["u_ins_torso"] / float(np.linalg.norm(last_coax["u_ins_torso"]))
        u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_ins)) * u_ins
        u_up = u_up / float(np.linalg.norm(u_up))
        u_front = np.cross(u_up, u_ins)
        u_front = u_front / float(np.linalg.norm(u_front))
        print(f"[BASIS] u_ins={np.round(u_ins,3)} u_front={np.round(u_front,3)} u_up={np.round(u_up,3)}")

        st = br.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)
        pL_c, RL_c = gk.forward_kinematics("left", q_cur[:7])[:2]
        pR_c, RR_c = gk.forward_kinematics("right", q_cur[7:])[:2]
        pL_pc = pL_c + RL_c @ offL
        pR_pc = pR_c + RR_c @ offR

        # Move left arm -25 mm along u_ins so hands meet centrally with ample torso clearance
        l_shift_dist = -0.025
        pL_so = pL_pc + l_shift_dist * u_ins
        # Align right arm front/back center to charger center using camera-frame 3D delta (small correction, clamped <= 20 mm)
        dc_cam = last_coax["c_b_cam"] - last_coax["c_w_cam"]
        dc_tor = R_to @ dc_cam
        df_err = float(np.dot(dc_tor, u_front))
        # Current separation along u_ins
        d_ins_cur = float(np.dot(pL_so - pR_pc, u_ins))
        target_d_pinch = 0.125  # ~25-30 mm tip-to-face air gap based on prior brackets
        r_adv = d_ins_cur - target_d_pinch
        r_front_corr = float(np.clip(-df_err, -0.020, 0.020))
        print(f"[STANDOFF] l_shift={l_shift_dist*1000:+.1f}mm d_ins_cur={d_ins_cur*1000:.1f}mm r_adv={r_adv*1000:+.1f}mm df_err={df_err*1000:+.1f}mm -> r_front_corr={r_front_corr*1000:+.1f}mm")

        pR_so = pR_pc + r_adv * u_ins + r_front_corr * u_front
        # Try with safety check; if self-collision margin tight at 125mm, step back to 132mm or 140mm
        moved_so = False
        for d_try in (target_d_pinch, 0.132, 0.140, 0.148):
            r_adv_t = float(np.dot(pL_so - pR_pc, u_ins)) - d_try
            pR_t = pR_pc + r_adv_t * u_ins + r_front_corr * u_front
            qL_t, eLp, eLr, mL_t = solve_pinch_ik("left", pL_so, RL_c, q_cur[:7], offL)
            qR_t, eRp, eRr, mR_t = solve_pinch_ik("right", pR_t, RR_c, q_cur[7:], offR)
            q14_t = np.concatenate([qL_t, qR_t])
            seg_t = br.checker.check_segment_14(q_cur, q14_t, check_self_collision=True)
            print(f"  [SO try d={d_try*1000:.0f}mm] mL={mL_t:.3f} mR={mR_t:.3f} seg={seg_t}")
            if eLp < 2.0 and eRp < 2.0 and seg_t.ok:
                br.safe_arm_move(q14_t, speed=0.12)
                time.sleep(0.6)
                moved_so = True
                break
        if not moved_so:
            print("[STANDOFF] WARN: full standoff blocked by self-collision check; keeping current safe pose for inspection.")

        # ------------------------------------------------------------------
        # Step 1.4b: Check right_wrist roll alignment (up to 2 damped iters)
        # ------------------------------------------------------------------
        roll_sign = 1.0
        prev_abs_roll = None
        last_rw_info = None
        for r_it in range(3):
            rw_img = get_fresh_wrist(br, "right_wrist", 0.30)
            if rw_img is None:
                print(f"[ROLL it={r_it}] no right_wrist frame")
                break
            rinfo = measure_rw_roll(rw_img)
            last_rw_info = rinfo
            if not rinfo["ok"]:
                print(f"[ROLL it={r_it}] FAILED: {rinfo['error']}")
                break
            rerr = rinfo["roll_err_deg"]
            print(
                f"[ROLL it={r_it}] slot={rinfo['slot_ang_deg']:+.1f}d plug={rinfo['plug_ang_deg']}d "
                f"err={rerr} pfrac={rinfo['purple_frac']:.2f} aspect={rinfo['slot_aspect']:.2f} "
                f"slot_px=({rinfo['slot_center_px'][0]:.0f},{rinfo['slot_center_px'][1]:.0f})"
            )
            if rerr is None or abs(rerr) <= 3.0 or r_it == 2:
                break
            if prev_abs_roll is not None and abs(rerr) > prev_abs_roll + 0.5:
                roll_sign = -roll_sign
                print(f"  -> roll error grew ({prev_abs_roll:.1f} -> {abs(rerr):.1f}), reversing sign to {roll_sign:+.0f}")
            prev_abs_roll = abs(rerr)
            d_roll = float(np.clip(0.80 * rerr, -12.0, 12.0)) * roll_sign
            st = br.state()
            q_cur = np.asarray(st["arm_q"], dtype=float)
            pR_c, RR_c = gk.forward_kinematics("right", q_cur[7:])[:2]
            pR_pc = pR_c + RR_c @ offR
            RR_n = rotvec_to_mat(np.radians(d_roll) * u_ins) @ RR_c
            qR_n, eRp, eRr, mR_n = solve_pinch_ik("right", pR_pc, RR_n, q_cur[7:], offR)
            q14_n = np.concatenate([q_cur[:7], qR_n])
            seg_r = br.checker.check_segment_14(q_cur, q14_n, check_self_collision=True)
            if eRp < 2.0 and eRr < 1.5 and mR_n >= 0.05 and seg_r.ok:
                print(f"  -> apply roll {d_roll:+.1f}d around u_ins (mR={mR_n:.3f})")
                br.safe_arm_move(q14_n, speed=0.10)
                time.sleep(0.5)
            else:
                print(f"  -> roll step skipped: err=({eRp:.1f}mm,{eRr:.1f}d) mR={mR_n:.3f} seg={seg_r}")
                break

        # Final verification measurement at standoff
        final_coax = measure_coaxiality_3d(br, R_to, seed=99)
        if final_coax["ok"]:
            u_ins = final_coax["u_ins_torso"] / float(np.linalg.norm(final_coax["u_ins_torso"]))
            u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_ins)) * u_ins
            u_up = u_up / float(np.linalg.norm(u_up))
            u_front = np.cross(u_up, u_ins)
            u_front = u_front / float(np.linalg.norm(u_front))
            print(
                f"[FINAL_COAX] ang={final_coax['ang_coax_deg']:.2f}d "
                f"drv={np.round(final_coax['rot_vec_torso_deg'],1)} "
                f"gap~{final_coax['gap_est_mm']:.1f}mm "
                f"2d_usb={final_coax['ang2d_usb_deg']:+.1f}d 2d_chg={final_coax['ang2d_chg_deg']:+.1f}d"
            )
        else:
            print(f"[FINAL_COAX] FAILED: {final_coax['error']}")

        rw_final = get_fresh_wrist(br, "right_wrist", 0.20)
        final_rw = measure_rw_roll(rw_final) if rw_final is not None else {"ok": False, "error": "no_frame"}
        save_views(br, "standoff", coax=final_coax if final_coax.get("ok") else None, rw_info=final_rw)

        st_f = br.state()
        q_f = np.asarray(st_f["arm_q"], dtype=float)
        pL_f, RL_f = gk.forward_kinematics("left", q_f[:7])[:2]
        pR_f, RR_f = gk.forward_kinematics("right", q_f[7:])[:2]
        pL_pf = pL_f + RL_f @ offL
        pR_pf = pR_f + RR_f @ offR
        rel_f = pR_pf - pL_pf
        state_out = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "q14": q_f.tolist(),
            "waist_q": list(st_f.get("waist_q", [0.0, 0.0, 0.0])),
            "pL_pinch_m": pL_pf.tolist(),
            "pR_pinch_m": pR_pf.tolist(),
            "rel_pinch_mm": (rel_f * 1000.0).tolist(),
            "d_pinch_mm": float(np.linalg.norm(rel_f) * 1000.0),
            "u_ins": u_ins.tolist(),
            "u_front": u_front.tolist(),
            "u_up": u_up.tolist(),
            "ang_coax_deg": final_coax.get("ang_coax_deg") if final_coax.get("ok") else None,
            "rot_vec_torso_deg": final_coax.get("rot_vec_torso_deg").tolist() if final_coax.get("ok") else None,
            "gap_est_mm": final_coax.get("gap_est_mm") if final_coax.get("ok") else None,
            "blue_to_face_mm": final_coax.get("blue_to_face_mm") if final_coax.get("ok") else None,
            "rw_roll": final_rw,
            "coax_history": coax_history,
            "hand_frc_raw": st_f["hand_frc_raw"],
            "hand_ang_raw": st_f["hand_ang_raw"],
        }
        (OUT_DIR / "standoff_state.json").write_text(json.dumps(state_out, indent=2), encoding="utf-8")
        print(f"[DONE] Saved standoff views + standoff_state.json | d_pinch={state_out['d_pinch_mm']:.1f}mm | L_frc={st_f['hand_frc_raw']['left']} R_frc={st_f['hand_frc_raw']['right']}")
        br.safe_arm_hold()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
