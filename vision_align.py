"""Dual-view visual alignment trackers for G1 bimanual USB-A insertion.

Components:
  - RightWristTracker: Eye-in-hand tracker on 1280x720 right wrist USB camera (05A3:9230).
    Uses wide/tight ROI crops and spatial anchoring to separate the white charger,
    dark USB-A female slot, translucent blue U-disk, and silver metallic plug tip
    from the dark TV, diagonal black wrist cable, and blue wall poster.
  - HeadD435Aligner: Coarse relative alignment on 640x480 head D435i RGB(-D).
    Uses the real measured +11.0 deg extra downward pitch offset when lifting to 3D
    (never trusts the steeper 16.5 deg value stored in hand_eye_calib.json).
  - OllamaVisualVerifier: Optional slow semantic verifier (outside 10-18 Hz loop).
"""

import base64
from dataclasses import dataclass, field
import json
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from .paths import ensure_auto_grasp_on_path

ensure_auto_grasp_on_path()

from g1_kinematics import R_LINK_FROM_OPT, URDF_D435_RPY, URDF_D435_XYZ, make_transform, rpy_to_rot  # noqa: E402
from perception_tracker import _green_table_mask  # noqa: E402
from vlm_agent import extract_json_object  # noqa: E402

# (x0, y0, x1, y1) on 1280x720 right wrist image
ROI_WIDE = (440, 180, 1280, 720)
ROI_TIGHT = (560, 240, 1280, 720)

# Verified physical D435i extra downward pitch relative to URDF nominal
MEASURED_D435_EXTRA_PITCH_DEG = 11.0


@dataclass
class RightWristObservation:
    ok: bool
    roi_box: Tuple[int, int, int, int]
    charger_bbox: Optional[Tuple[int, int, int, int]] = None
    charger_face_x: Optional[float] = None
    slot_center_px: Optional[Tuple[float, float]] = None
    slot_bbox: Optional[Tuple[int, int, int, int]] = None
    slot_angle_deg: float = 0.0
    blue_bbox: Optional[Tuple[int, int, int, int]] = None
    blue_front_x: Optional[float] = None
    plug_tip_px: Optional[Tuple[float, float]] = None
    plug_bbox: Optional[Tuple[int, int, int, int]] = None
    silver_area_px: float = 0.0
    du_px: Optional[float] = None
    dv_px: Optional[float] = None
    gap_px: Optional[float] = None
    bottom_crop_risk: bool = False
    visual_phase: str = "NO_TARGET"
    confidence: float = 0.0
    notes: List[str] = field(default_factory=list)


class RightWristTracker:
    """Deterministic OpenCV eye-in-hand tracker for the rigid right wrist camera."""

    def __init__(
        self,
        roi: Tuple[int, int, int, int] = ROI_WIDE,
        silver_seated_max_px: float = 350.0,
        silver_partial_max_px: float = 1400.0,
        bottom_margin_px: int = 15,
    ):
        self.roi = tuple(int(v) for v in roi)
        self.silver_seated_max_px = float(silver_seated_max_px)
        self.silver_partial_max_px = float(silver_partial_max_px)
        self.bottom_margin_px = int(bottom_margin_px)
        self._last_charger_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_slot_center: Optional[Tuple[float, float]] = None

    def reset_temporal(self) -> None:
        self._last_charger_bbox = None
        self._last_slot_center = None

    def _detect_blue_usb(
        self, hsv: np.ndarray, x0: int, y0: int, w_img: int, h_img: int
    ) -> Tuple[Optional[Tuple[int, int, int, int]], np.ndarray]:
        """Locate translucent blue U-disk strictly in the lower-right foreground."""
        h_roi, w_roi = hsv.shape[:2]
        mask = ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 138) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 35)).astype(
            np.uint8
        ) * 255

        # Spatial gate: reject the blue wall poster in the upper half of the 1280x720 image
        y_gate = max(0, int(0.64 * h_img) - y0)  # y >= ~460 px globally
        x_gate = max(0, int(0.63 * w_img) - x0)  # x >= ~806 px globally
        mask[:y_gate, :] = 0
        mask[:, :x_gate] = 0

        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)

        n_lbl, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = None
        for i in range(1, n_lbl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < 400.0:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT]) + x0
            by = int(stats[i, cv2.CC_STAT_TOP]) + y0
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            # Prefer large lower-right component
            score = area + 2.0 * (bx + bw) + 3.0 * (by + bh)
            if best is None or score > best[0]:
                best = (score, (bx, by, bx + bw, by + bh))
        return (None if best is None else best[1]), mask

    def _detect_white_charger(
        self,
        hsv: np.ndarray,
        x0: int,
        y0: int,
        w_img: int,
        h_img: int,
        blue_bbox: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        """Locate the white Huawei charger face below the TV and above the foreground wrist dome."""
        mask = ((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 168)).astype(np.uint8) * 255

        # Spatial gate: below dark TV (y >= 360) and in charger horizontal zone (x >= 680)
        y_top_gate = max(0, int(0.50 * h_img) - y0)   # ~360 px
        x_left_gate = max(0, int(0.53 * w_img) - x0)  # ~678 px
        mask[:y_top_gate, :] = 0
        mask[:, :x_left_gate] = 0

        # Suppress bright white bottom foreground thumb/wrist-shell dome (left of blue U-disk & bottom strip)
        y_dome = max(0, int(0.90 * h_img) - y0)  # ~648 px
        x_dome_right = max(0, int(0.76 * w_img) - x0)  # ~972 px
        mask[y_dome:, :x_dome_right] = 0

        kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern_close)

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = None
        anchor_x = float(blue_bbox[0] - 90.0) if blue_bbox is not None else 940.0
        anchor_y = float(blue_bbox[1] - 40.0) if blue_bbox is not None else 520.0

        for i in range(1, n_lbl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < 4500.0:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT]) + x0
            by = int(stats[i, cv2.CC_STAT_TOP]) + y0
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if bw < 60 or bh < 60:
                continue
            aspect = bw / max(float(bh), 1.0)
            if aspect > 4.2:
                continue
            if bx + bw < 840:
                continue
            if by + bh < 480:
                continue
            cx = float(centroids[i][0]) + x0
            cy = float(centroids[i][1]) + y0
            dist_anchor = math.hypot(cx - anchor_x, cy - anchor_y)
            top_touch_pen = 5000.0 if (by <= y0 + y_top_gate + 3 and bh < 140) else 0.0
            score = area - 40.0 * dist_anchor - top_touch_pen
            if best is None or score > best[0]:
                comp_mask = (labels == i).astype(np.uint8) * 255
                best = (score, (bx, by, bx + bw, by + bh), comp_mask)

        if best is None:
            return None, None
        return best[1], best[2]

    def _detect_silver_plug(
        self,
        hsv: np.ndarray,
        gray: np.ndarray,
        x0: int,
        y0: int,
        charger_mask: Optional[np.ndarray],
        charger_bbox: Optional[Tuple[int, int, int, int]],
        blue_bbox: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[int, int, int, int]], float]:
        """Locate the warm metallic USB-A plug tip immediately left of the blue U-disk.

        Empirical HSV signature verified across 231739/001440/235256:
          - Exposed silver plug: H in [0..42] or [160..179], S in [14..95], V in [45..165]
            with crisp metallic texture right next to blue_front_x.
          - Matte white charger plastic (even shaded): cool hue or S < 14 / V > 165.
        """
        h_roi, w_roi = hsv.shape[:2]
        if blue_bbox is not None:
            bx0, by0, _bx1, by1 = blue_bbox
            sx0 = max(0, bx0 - 75 - x0)
            sx1 = min(w_roi, bx0 + 18 - x0)
            sy0 = max(0, by0 - 45 - y0)
            sy1 = min(h_roi, by1 - 5 - y0)
        elif charger_bbox is not None:
            _cx0, cy0, cx1, cy1 = charger_bbox
            sx0 = max(0, cx1 - 90 - x0)
            sx1 = min(w_roi, cx1 + 25 - x0)
            sy0 = max(0, cy0 + 40 - y0)
            sy1 = min(h_roi, cy1 + 20 - y0)
        else:
            return None, None, 0.0

        if sx1 <= sx0 + 6 or sy1 <= sy0 + 6:
            return None, None, 0.0

        sub_hsv = hsv[sy0:sy1, sx0:sx1]
        sub_gray = gray[sy0:sy1, sx0:sx1]
        h_ch, s_ch, v_ch = sub_hsv[:, :, 0], sub_hsv[:, :, 1], sub_hsv[:, :, 2]

        warm_hue = (h_ch <= 42) | (h_ch >= 160)
        metallic = (warm_hue & (s_ch >= 14) & (s_ch <= 95) & (v_ch >= 45) & (v_ch <= 165)).astype(np.uint8) * 255
        # Suppress pure white charger body pixels
        if charger_mask is not None:
            sub_chg = charger_mask[sy0:sy1, sx0:sx1]
            metallic[sub_chg > 0] = 0

        # Require slight local gradient nearby to exclude smooth flat shadow walls
        grad = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(grad, grad_y)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        metallic = cv2.morphologyEx(metallic, cv2.MORPH_OPEN, kern)
        metallic = cv2.morphologyEx(metallic, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)))

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(metallic, connectivity=8)
        target_x = float((blue_bbox[0] - 25) - x0) if blue_bbox is not None else float(sx0 + (sx1 - sx0) * 0.5)
        best = None
        total_silver_px = 0.0
        for i in range(1, n_lbl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if not (120.0 <= area <= 7000.0):
                continue
            lx = int(stats[i, cv2.CC_STAT_LEFT]) + sx0
            ly = int(stats[i, cv2.CC_STAT_TOP]) + sy0
            lw = int(stats[i, cv2.CC_STAT_WIDTH])
            lh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if lh < 20:
                continue
            # Reject components without real metallic edge/hole contrast
            comp_g = float(np.mean(gmag[labels == i]))
            if comp_g < 18.0:
                continue
            cx = float(centroids[i][0]) + sx0
            cy = float(centroids[i][1]) + sy0
            dist_x = abs(cx - target_x)
            aspect = lw / max(float(lh), 1.0)
            aspect_bonus = 250.0 if 0.22 <= aspect <= 1.15 else 0.0
            score = area + aspect_bonus + 8.0 * comp_g - 18.0 * dist_x
            if dist_x <= 60.0:
                total_silver_px += area
            if best is None or score > best[0]:
                best = (score, (cx + x0, cy + y0), (lx + x0, ly + y0, lx + lw + x0, ly + lh + y0), area)

        if best is None:
            return None, None, 0.0
        return best[1], best[2], float(total_silver_px)

    def _detect_slot(
        self,
        gray: np.ndarray,
        x0: int,
        y0: int,
        charger_mask: np.ndarray,
        charger_bbox: Tuple[int, int, int, int],
        plug_tip_px: Optional[Tuple[float, float]],
        blue_bbox: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[int, int, int, int]], float]:
        """Detect the dark rectangular USB-A female slot on the white charger's front face.

        Strictly constrained to the interior of the closed white charger silhouette so the
        diagonal black cable on the left and the black TV above can NEVER match.
        """
        cx0, cy0, cx1, cy1 = charger_bbox
        # Fill interior holes of the white charger (that's where the dark slot lives!)
        chg_closed = cv2.morphologyEx(charger_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        contours, _ = cv2.findContours(chg_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, 0.0
        filled = np.zeros_like(charger_mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

        # Slightly erode to exclude charger outer black background silhouette
        inner = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        # Dark slot pixels relative to white charger brightness
        chg_vals = gray[charger_mask > 0]
        if chg_vals.size < 50:
            return None, None, 0.0
        chg_med = float(np.median(chg_vals))
        dark_thresh = min(135.0, chg_med - 55.0)
        slot_mask = ((gray < dark_thresh) & (inner > 0)).astype(np.uint8) * 255
        slot_mask = cv2.morphologyEx(slot_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        slot_mask = cv2.morphologyEx(slot_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(slot_mask, connectivity=8)
        if plug_tip_px is not None:
            ref_x, ref_y = plug_tip_px
        elif blue_bbox is not None:
            ref_x, ref_y = float(blue_bbox[0] - 40.0), float(0.5 * (blue_bbox[1] + blue_bbox[3]))
        else:
            ref_x, ref_y = float(cx0 + 0.72 * (cx1 - cx0)), float(cy0 + 0.62 * (cy1 - cy0))

        best = None
        for i in range(1, n_lbl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if not (100.0 <= area <= 8000.0):
                continue
            lx = int(stats[i, cv2.CC_STAT_LEFT]) + x0
            ly = int(stats[i, cv2.CC_STAT_TOP]) + y0
            lw = int(stats[i, cv2.CC_STAT_WIDTH])
            lh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if lh < 18 or lw < 5:
                continue
            # USB-A slot appears vertically elongated in the right-wrist camera
            aspect = lh / max(float(lw), 1.0)
            if aspect < 1.1:
                continue
            scx = float(centroids[i][0]) + x0
            scy = float(centroids[i][1]) + y0
            dist = math.hypot(scx - ref_x, scy - ref_y)
            # Compute slot tilt angle via minAreaRect on component pixels
            pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)  # (x, y)
            angle_deg = 0.0
            if pts.shape[0] >= 10:
                (_mc, (rw, rh), raw_ang) = cv2.minAreaRect(pts)
                # Normalize tilt relative to vertical slot axis (0 deg = upright vertical)
                if rw > rh:
                    angle_deg = float(raw_ang + 90.0)
                else:
                    angle_deg = float(raw_ang)
                if angle_deg > 45.0:
                    angle_deg -= 90.0
                elif angle_deg < -45.0:
                    angle_deg += 90.0
            score = min(area, 2500.0) + 120.0 * min(aspect, 4.0) - 8.0 * dist
            if best is None or score > best[0]:
                best = (score, (scx, scy), (lx, ly, lx + lw, ly + lh), angle_deg)

        if best is None:
            return None, None, 0.0
        return best[1], best[2], round(best[3], 2)

    def detect(self, bgr: np.ndarray) -> RightWristObservation:
        if bgr is None or bgr.size == 0:
            return RightWristObservation(ok=False, roi_box=self.roi, notes=["empty_frame"])
        h_img, w_img = bgr.shape[:2]
        x0, y0, x1, y1 = self.roi
        x0 = max(0, min(x0, w_img - 1))
        y0 = max(0, min(y0, h_img - 1))
        x1 = max(x0 + 1, min(x1, w_img))
        y1 = max(y0 + 1, min(y1, h_img))
        roi_bgr = bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        notes: List[str] = []
        blue_bbox, _ = self._detect_blue_usb(hsv, x0, y0, w_img, h_img)
        charger_bbox, charger_mask = self._detect_white_charger(hsv, x0, y0, w_img, h_img, blue_bbox)

        bottom_crop_risk = False
        blue_front_x = None
        if blue_bbox is not None:
            blue_front_x = float(blue_bbox[0])
            bottom_crop_risk = blue_bbox[3] >= (h_img - self.bottom_margin_px)
            if bottom_crop_risk:
                notes.append(f"bottom_crop_risk(y_max={blue_bbox[3]})")

        if charger_bbox is None and blue_bbox is None:
            return RightWristObservation(
                ok=False,
                roi_box=(x0, y0, x1, y1),
                bottom_crop_risk=bottom_crop_risk,
                visual_phase="NO_TARGET",
                notes=["no_charger_or_blue_usb"],
            )

        plug_tip_px, plug_bbox, silver_area_px = self._detect_silver_plug(
            hsv, gray, x0, y0, charger_mask, charger_bbox, blue_bbox
        )

        slot_center_px = None
        slot_bbox = None
        slot_angle_deg = 0.0
        charger_face_x = None
        if charger_bbox is not None and charger_mask is not None:
            charger_face_x = float(charger_bbox[2])
            slot_center_px, slot_bbox, slot_angle_deg = self._detect_slot(
                gray, x0, y0, charger_mask, charger_bbox, plug_tip_px, blue_bbox
            )

        du_px = None
        dv_px = None
        if slot_center_px is not None and plug_tip_px is not None:
            du_px = float(slot_center_px[0] - plug_tip_px[0])
            dv_px = float(slot_center_px[1] - plug_tip_px[1])
        elif slot_center_px is not None and blue_bbox is not None:
            du_px = float(slot_center_px[0] - blue_bbox[0])
            dv_px = float(slot_center_px[1] - (0.5 * (blue_bbox[1] + blue_bbox[3])))

        gap_px = None
        if blue_front_x is not None and charger_face_x is not None:
            gap_px = float(blue_front_x - charger_face_x)

        # Classify visual phase using silver-plug occlusion + charger-blue proximity + slot visibility
        if charger_bbox is None or blue_bbox is None:
            phase = "NO_TARGET"
            conf = 0.1
        else:
            # Overlap: blue leading edge sits flush/overlapping with charger body silhouette, and silver disappeared.
            blue_overlap = (gap_px is not None and gap_px <= 12.0)
            slot_visible = slot_center_px is not None
            if (blue_overlap or (not slot_visible)) and silver_area_px <= self.silver_seated_max_px:
                phase = "SEATED_FLUSH"
                conf = 0.85 if not slot_visible else 0.72
            elif blue_overlap or (silver_area_px <= self.silver_partial_max_px and (gap_px is not None and gap_px <= 35.0)):
                phase = "PARTIAL_INSERT"
                conf = 0.75
            elif du_px is not None and dv_px is not None and abs(du_px) <= 45.0 and abs(dv_px) <= 25.0:
                phase = "ALIGNED_PRE_INSERT"
                conf = 0.88 if slot_visible else 0.65
            else:
                phase = "APPROACH"
                conf = 0.80 if (slot_visible and plug_tip_px is not None) else 0.55

        if charger_bbox is not None:
            self._last_charger_bbox = charger_bbox
        if slot_center_px is not None:
            self._last_slot_center = slot_center_px

        ok = (charger_bbox is not None) and (blue_bbox is not None)
        return RightWristObservation(
            ok=ok,
            roi_box=(x0, y0, x1, y1),
            charger_bbox=charger_bbox,
            charger_face_x=None if charger_face_x is None else round(charger_face_x, 1),
            slot_center_px=None if slot_center_px is None else (round(slot_center_px[0], 1), round(slot_center_px[1], 1)),
            slot_bbox=slot_bbox,
            slot_angle_deg=slot_angle_deg,
            blue_bbox=blue_bbox,
            blue_front_x=None if blue_front_x is None else round(blue_front_x, 1),
            plug_tip_px=None if plug_tip_px is None else (round(plug_tip_px[0], 1), round(plug_tip_px[1], 1)),
            plug_bbox=plug_bbox,
            silver_area_px=round(silver_area_px, 1),
            du_px=None if du_px is None else round(du_px, 1),
            dv_px=None if dv_px is None else round(dv_px, 1),
            gap_px=None if gap_px is None else round(gap_px, 1),
            bottom_crop_risk=bottom_crop_risk,
            visual_phase=phase,
            confidence=round(conf, 2),
            notes=notes,
        )

    @staticmethod
    def draw_overlay(bgr: np.ndarray, obs: RightWristObservation, crop_to_roi: bool = True) -> np.ndarray:
        out = bgr.copy()
        x0, y0, x1, y1 = obs.roi_box
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (120, 120, 120), 1)
        if obs.charger_bbox is not None:
            cv2.rectangle(out, obs.charger_bbox[:2], obs.charger_bbox[2:], (255, 255, 255), 2)
        if obs.blue_bbox is not None:
            clr = (0, 165, 255) if obs.bottom_crop_risk else (255, 160, 0)
            cv2.rectangle(out, obs.blue_bbox[:2], obs.blue_bbox[2:], clr, 2)
        if obs.plug_bbox is not None:
            cv2.rectangle(out, obs.plug_bbox[:2], obs.plug_bbox[2:], (0, 255, 255), 2)
        if obs.plug_tip_px is not None:
            cv2.circle(out, (int(obs.plug_tip_px[0]), int(obs.plug_tip_px[1])), 6, (0, 255, 255), -1)
        if obs.slot_bbox is not None:
            cv2.rectangle(out, obs.slot_bbox[:2], obs.slot_bbox[2:], (0, 0, 255), 2)
        if obs.slot_center_px is not None:
            cv2.circle(out, (int(obs.slot_center_px[0]), int(obs.slot_center_px[1])), 6, (0, 0, 255), -1)
        if obs.slot_center_px is not None and obs.plug_tip_px is not None:
            cv2.line(
                out,
                (int(obs.plug_tip_px[0]), int(obs.plug_tip_px[1])),
                (int(obs.slot_center_px[0]), int(obs.slot_center_px[1])),
                (0, 255, 0),
                2,
            )
        txt = (
            f"{obs.visual_phase} ag={obs.silver_area_px:.0f} "
            f"gap={obs.gap_px if obs.gap_px is not None else 'N/A'} "
            f"ang={obs.slot_angle_deg:+.1f}d"
        )
        tx, ty = (x0 + 8, y0 + 26)
        cv2.rectangle(out, (x0 + 4, y0 + 4), (x0 + 520, y0 + 62), (0, 0, 0), -1)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)
        if crop_to_roi:
            return out[y0:y1, x0:x1].copy()
        return out


@dataclass
class HeadAlignObservation:
    ok: bool
    charger_bbox: Optional[Tuple[int, int, int, int]] = None
    blue_bbox: Optional[Tuple[int, int, int, int]] = None
    charger_px: Optional[Tuple[float, float]] = None
    blue_px: Optional[Tuple[float, float]] = None
    du_px: Optional[float] = None
    dv_px: Optional[float] = None
    rel_torso_m: Optional[List[float]] = None
    top_crop_risk: bool = False
    notes: List[str] = field(default_factory=list)


class HeadD435Aligner:
    """Coarse relative alignment on head D435i (640x480) above the green tabletop."""

    def __init__(self, extra_pitch_deg: float = MEASURED_D435_EXTRA_PITCH_DEG, top_margin_px: int = 12):
        self.extra_pitch_deg = float(extra_pitch_deg)
        self.top_margin_px = int(top_margin_px)

    def torso_from_opt_measured(self) -> np.ndarray:
        """Return nominal URDF extrinsic adjusted by the live-measured +11.0 deg downward pitch."""
        rpy = URDF_D435_RPY + np.array([0.0, math.radians(self.extra_pitch_deg), 0.0], dtype=float)
        return make_transform(rpy_to_rot(*rpy), URDF_D435_XYZ) @ make_transform(R_LINK_FROM_OPT, np.zeros(3))

    def detect(
        self,
        rgb_bgr: np.ndarray,
        depth_m: Optional[np.ndarray] = None,
        intr: Optional[Dict[str, float]] = None,
    ) -> HeadAlignObservation:
        if rgb_bgr is None or rgb_bgr.size == 0:
            return HeadAlignObservation(ok=False, notes=["empty_frame"])
        h, w = rgb_bgr.shape[:2]
        hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
        green = _green_table_mask(rgb_bgr)
        not_green = (green == 0)

        # Restrict to upper-center interaction region (ignore thighs/bottom cables and far right robot arm)
        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[0 : int(0.45 * h), int(0.10 * w) : int(0.65 * w)] = True

        # White charger (left side of interaction zone)
        w_mask = (((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 180)) & not_green & roi_mask).astype(np.uint8) * 255
        w_mask[:, int(0.45 * w) :] = 0
        w_mask = cv2.morphologyEx(w_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        w_mask = cv2.morphologyEx(w_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        charger_bbox = None
        charger_px = None
        n_l, _lb, st, ct = cv2.connectedComponentsWithStats(w_mask, connectivity=8)
        best_w = None
        for i in range(1, n_l):
            area = float(st[i, cv2.CC_STAT_AREA])
            if area < 600.0:
                continue
            bx, by, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
            if best_w is None or area > best_w[0]:
                best_w = (area, (bx, by, bx + bw, by + bh), (float(ct[i][0]), float(ct[i][1])))
        if best_w is not None:
            charger_bbox = best_w[1]
            charger_px = best_w[2]

        # Blue U-disk (right side of charger)
        b_mask = (((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 138) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 40)) & roi_mask).astype(
            np.uint8
        ) * 255
        b_mask[:, : int(0.28 * w)] = 0
        b_mask = cv2.morphologyEx(b_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        b_mask = cv2.morphologyEx(b_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        blue_bbox = None
        blue_px = None
        n_b, _lb2, st2, ct2 = cv2.connectedComponentsWithStats(b_mask, connectivity=8)
        best_b = None
        for i in range(1, n_b):
            area = float(st2[i, cv2.CC_STAT_AREA])
            if area < 200.0:
                continue
            bx, by, bw, bh = int(st2[i, 0]), int(st2[i, 1]), int(st2[i, 2]), int(st2[i, 3])
            # Exclude tiny 3M sticker fragments lower down
            if by > int(0.32 * h):
                continue
            if best_b is None or area > best_b[0]:
                best_b = (area, (bx, by, bx + bw, by + bh), (float(ct2[i][0]), float(ct2[i][1])))
        if best_b is not None:
            blue_bbox = best_b[1]
            blue_px = best_b[2]

        top_crop_risk = False
        notes: List[str] = []
        if charger_bbox is not None and charger_bbox[1] <= self.top_margin_px:
            top_crop_risk = True
            notes.append(f"charger_near_top_edge(y0={charger_bbox[1]})")
        if blue_bbox is not None and blue_bbox[1] <= self.top_margin_px:
            top_crop_risk = True
            notes.append(f"blue_usb_near_top_edge(y0={blue_bbox[1]})")

        du_px = None
        dv_px = None
        rel_torso_m = None
        if charger_px is not None and blue_px is not None:
            du_px = float(charger_px[0] - blue_px[0])
            dv_px = float(charger_px[1] - blue_px[1])
            if depth_m is not None and intr is not None:
                p_c = self._backproject_median(depth_m, charger_bbox, intr)
                p_b = self._backproject_median(depth_m, blue_bbox, intr)
                if p_c is not None and p_b is not None:
                    R_to = self.torso_from_opt_measured()[:3, :3]
                    rel = R_to @ (p_c - p_b)
                    rel_torso_m = [round(float(x), 4) for x in rel]

        ok = (charger_bbox is not None) and (blue_bbox is not None)
        return HeadAlignObservation(
            ok=ok,
            charger_bbox=charger_bbox,
            blue_bbox=blue_bbox,
            charger_px=None if charger_px is None else (round(charger_px[0], 1), round(charger_px[1], 1)),
            blue_px=None if blue_px is None else (round(blue_px[0], 1), round(blue_px[1], 1)),
            du_px=None if du_px is None else round(du_px, 1),
            dv_px=None if dv_px is None else round(dv_px, 1),
            rel_torso_m=rel_torso_m,
            top_crop_risk=top_crop_risk,
            notes=notes,
        )

    @staticmethod
    def _backproject_median(depth_m: np.ndarray, bbox: Tuple[int, int, int, int], intr: Dict[str, float]) -> Optional[np.ndarray]:
        x0, y0, x1, y1 = bbox
        patch = depth_m[max(0, y0) : y1, max(0, x0) : x1]
        valid = patch[np.isfinite(patch) & (patch > 0.20) & (patch < 0.90)]
        if valid.size < 10:
            return None
        z = float(np.median(valid))
        u = 0.5 * (x0 + x1)
        v = 0.5 * (y0 + y1)
        fx = float(intr["fx"])
        fy = float(intr["fy"])
        cx = float(intr.get("ppx", intr.get("cx", depth_m.shape[1] * 0.5)))
        cy = float(intr.get("ppy", intr.get("cy", depth_m.shape[0] * 0.5)))
        return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=float)


class OllamaVisualVerifier:
    """Optional slow System-2 semantic verifier via local Ollama (strictly off the control loop)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1/chat/completions",
        model: str = "qwen3-vl:4b-instruct",
        timeout_s: float = 20.0,
    ):
        self.base_url = base_url
        self.model = model
        self.timeout_s = float(timeout_s)
        self.session = requests.Session()
        self.session.trust_env = False

    def verify_state(self, bgr: np.ndarray, stage_hint: str = "pre_insert") -> dict:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {"ok": False, "error": "jpeg_encode_failed"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = (
            f"You are inspecting a robot right-wrist camera during bimanual USB-A insertion (stage={stage_hint}). "
            "Reply ONLY with valid JSON: "
            '{"aligned": true/false, "seated": true/false, "slipped_or_bent": true/false, "reason": "short string"}.'
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        try:
            r = self.session.post(self.base_url, json=payload, timeout=self.timeout_s)
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
            obj = extract_json_object(txt)
            obj["ok"] = True
            return obj
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
