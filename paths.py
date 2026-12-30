"""Canonical paths, import wiring, and verified pose constants for g1_rua."""

from pathlib import Path
import sys

RUA_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = RUA_DIR.parent
AUTO_GRASP_DIR = WORKSPACE_DIR / "g1_auto_grasp"
OUTPUTS_DIR = RUA_DIR / "outputs"
STAGE0_OUT_DIR = OUTPUTS_DIR / "stage0_replay"
LIVE_RUNS_DIR = OUTPUTS_DIR / "runs"

ENV_MAP_PATH = AUTO_GRASP_DIR / "env_map.json"
HAND_CALIB_PATH = AUTO_GRASP_DIR / "hand_calibration.json"
HAND_PROFILE_PATH = AUTO_GRASP_DIR / "hand_grasp_profile.json"
RUNS_DIR = AUTO_GRASP_DIR / "runs"

BENCHMARK_EPISODES = (
    "teleop_ep_20261229_231739",
    "teleop_ep_20261230_001440",
    "teleop_ep_20261229_235256",
)


def ensure_auto_grasp_on_path() -> Path:
    """Insert g1_auto_grasp onto sys.path once without modifying its contents."""
    s = str(AUTO_GRASP_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)
    return AUTO_GRASP_DIR


ensure_auto_grasp_on_path()

import numpy as np  # noqa: E402

try:
    from exo_teleop_win import (  # noqa: E402
        HI as _EXO_HI,
        LO as _EXO_LO,
        READY_ARM_14 as _EXO_READY_ARM_14,
        READY_OVER_HIGH_14 as _EXO_READY_OVER_HIGH_14,
        READY_WING_HIGH_14 as _EXO_READY_WING_HIGH_14,
        READY_WING_OUT_14 as _EXO_READY_WING_OUT_14,
        REST_ARM_14 as _EXO_REST_ARM_14,
    )

    REST_ARM_14 = list(_EXO_REST_ARM_14)
    READY_WING_OUT_14 = list(_EXO_READY_WING_OUT_14)
    READY_WING_HIGH_14 = list(_EXO_READY_WING_HIGH_14)
    READY_OVER_HIGH_14 = list(_EXO_READY_OVER_HIGH_14)
    READY_ARM_14 = list(_EXO_READY_ARM_14)
    LO = np.asarray(_EXO_LO, dtype=float).copy()
    HI = np.asarray(_EXO_HI, dtype=float).copy()
    POSE_SOURCE = "exo_teleop_win"
except Exception:
    # Verified fallback mirrors matching RUA_HANDOFF.md & Unitree G1-29 URDF (0.04 rad margin).
    REST_ARM_14 = [
        0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0,
        0.29, -0.14, 0.0, 0.98, 0.0, 0.0, 0.0,
    ]
    READY_WING_OUT_14 = [
        0.55, 1.75, 0.0, 1.35, 0.0, 0.0, 0.0,
        0.55, -1.75, 0.0, 1.35, 0.0, 0.0, 0.0,
    ]
    READY_WING_HIGH_14 = [
        -0.30, 1.75, 0.0, 0.05, 0.0, 0.0, 0.0,
        -0.30, -1.75, 0.0, 0.05, 0.0, 0.0, 0.0,
    ]
    READY_OVER_HIGH_14 = [
        -0.78, 0.78, 0.15, -0.25, 0.0, 0.0, 0.0,
        -0.78, -0.78, -0.15, -0.25, 0.0, 0.0, 0.0,
    ]
    READY_ARM_14 = [
        0.087, 0.454, 0.087, -0.349, -0.436, 0.105, -0.942,
        0.087, -0.454, -0.087, -0.349, 0.436, 0.105, 0.942,
    ]
    LO = np.array([
        -3.0892, -1.5882, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
        -3.0892, -2.2515, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
    ], dtype=float) + 0.04
    HI = np.array([
        2.6704, 2.2515, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
        2.6704, 1.5882, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
    ], dtype=float) - 0.04
    POSE_SOURCE = "fallback_verified_constants"
