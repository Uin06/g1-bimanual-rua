# G1 Bimanual RUA — Autonomous Visual Pre-Alignment & Safe Insertion Stack

A safety-first **Robot-Use Agent (RUA)** and automated visual pre-alignment toolkit for bimanual connector insertion on a **Unitree G1-29 EDU** humanoid robot equipped with dual **Inspire RH56DFQ** dexterous hands.

> **Main VLA Project Repository**:
> The Dual-G1 / exoskeleton teleoperation, PC2 onboard C++/Python bridges, and 3-view `g1_exo_teleop_v1` data-collection platform live in the companion repository:
> **[Uin06/g1-bimanual-vla](https://github.com/Uin06/g1-bimanual-vla)**

Built as a standalone companion module (`g1_rua/`) alongside the main VLA data-collection stack (`g1_auto_grasp/`), this repository covers:

- **Offline RUA safety & force-observation stack** (28 cm held-object collision envelope, velocity/step clamps, zero-release bridge, contact/jam/slip state observer, 9/9 replay gates).
- **Two unattended visual pre-alignment pipelines** from `READY_ARM_14` with domain randomization (`±pos mm / ±ang deg`):
  - `geom`: Pure local D435i RGB-D (`OpenCV HSV + 3D RANSAC plane + 3D PCA`, no LLM).
  - `qwen`: Local **Qwen3-VL 4B** (`qwen3-vl:4b-instruct` via Ollama) with anti-hallucination **slot-only** grounding, fixed male-plug exclusion zone, **dual-arm cooperative Z/X split**, and **plug-agnostic / color-agnostic** default prompts.
  - `qwen-fast`: Saved anchor + live Qwen right-wrist fine visual check.
- **Data-collection quality tools**: 6-point read-only preflight checker (`preflight_collect.py`) and teleop episode integrity auditor (`audit_episodes.py`).
- **Leader–Follower 1:1 pose sync**: Ensures Leader G1 lands at the exact same 14-DoF joint pose as Follower G1 after pre-alignment (with `READY_OVER_HIGH_14` torso-safe fallback across 30/30 pairwise transitions).

---

## System Architecture

```mermaid
flowchart LR
    A["READY_ARM_14 (Slot Facing Up)"] --> B["HeldEnvelopeChecker (28 cm, 4 cm margin)"]
    B --> C["Stage A: Macro Facing Flip (via READY_OVER_HIGH_14)"]
    C --> D{"Pre-align Mode"}
    D -- "geom" --> E["Stage B/C: D435i RANSAC + 3D PCA Coaxiality"]
    D -- "qwen" --> F["Stage C: Qwen Head 2D Boxes + D435i 3D (50/50 Z-split)"]
    F --> G["Stage C2: Qwen Right-Wrist Slot-Only Servo (Dual-Arm Split)"]
    E --> H["Stage D: Domain Randomization (Retract-Only Axial Safety)"]
    G --> H
    H --> I["Leader-Follower 1:1 Sync (tol 0.025 rad, over_high fallback)"]
    I --> J["VLA 3-View Data Collection (front + left_wrist + right_wrist)"]
```

---

## Verified Unattended Real-Robot Results (from `READY_ARM_14`)

All 3 runs started from `READY_ARM_14` (`max_err <= 0.017 rad`) with **zero human/AI intervention**, target gap `25 mm`, and domain randomization `±12 mm / ±4°`:

| Metric | `--mode geom` | `--mode qwen` (Run #1) | `--mode qwen` (Run #2) |
|---|---|---|---|
| **Wall-Clock Time** | `28.1 s` | `43.0 s` | `39.6 s` |
| **Right-Wrist Convergence (`err_px`)** | Head-only (no LLM) | `319.8 → 230.8 → 138.7 → 62.4 → 37.0 px` (`COARSE_OK`) | `173.7 → 134.8 → 81.0 → 61.3 → 37.3 px` (`COARSE_OK`) |
| **Qwen Latency / Frame** | — | `1.00–1.14 s` | `1.02–1.07 s` |
| **Applied Random Pos (`mm`)** | `[-5.43, -2.85, -7.73]` | `[-2.61, +10.97, -1.23]` | `[-10.36, +6.96, -6.83]` |
| **Applied Random Ang (`deg`)** | `[+2.79, +3.29]` | `[-0.29, +3.29]` | `[-1.39, +1.56]` |
| **Post-Rand `coax / gap`** | `10.28° / 31.7 mm` | `8.00° / 33.7 mm` | `6.87° / 36.1 mm` |

### Visual Evidence

**`READY_ARM_14` Starting Stance** (slot faces straight UP; right wrist cannot see the slot yet):

| Overhead D435i (`ready_head.jpg`) | Right Wrist (`ready_rw.jpg`) |
|---|---|
| ![READY head](docs/assets/ready_head.jpg) | ![READY right wrist](docs/assets/ready_rw.jpg) |

**Autonomous Qwen3-VL Right-Wrist Closed-Loop Convergence (`slot-only` + plug exclusion):**

Run #1 (`319.8 px → 37.0 px`):
![Qwen Run 1 Convergence](docs/assets/verify_qwen1_strip.jpg)

Run #2 (`173.7 px → 37.3 px`):
![Qwen Run 2 Convergence](docs/assets/verify_qwen2_strip.jpg)

**Pure-Geometry `geom` Mode Debug Output (`verify_geom_dbg.jpg`):**
![Geom Debug](docs/assets/verify_geom_dbg.jpg)

---

## Module Map

| File | Purpose |
|---|---|
| `vla_prealign_reset.py` | Main unattended pre-alignment engine (`geom`, `qwen`, `qwen-fast`), dual-arm cooperative split, Stage D randomization, plug-agnostic prompts, `--interactive` menu, and Leader G1 auto-sync |
| `preflight_collect.py` | Read-only 6-point pre-collection checker (Follower/Leader gateways, USB wrist cameras, Ollama Qwen model, config JSONs, disk space) |
| `audit_episodes.py` | Dataset integrity auditor for `teleop_ep_*` episodes (duration, steps, Hz, 3-view balance, NaN/Inf joints, force sensor sanity) |
| `safety_bridge.py` | `HeldEnvelopeChecker` (28 cm held-object safety envelope) and `SafeRobotBridge` (clamps speed/step, blocks `/hand/cmd` during insertion, forbids `/arm/release`) |
| `force_observer.py` | Contact, jam, slip, and seated-state observer over RH56DFQ tactile/force sensors |
| `vision_align.py` | Camera-frame D435i 3D alignment & wrist visual feature helpers (with calibrated `11°` pitch correction) |
| `bimanual_skills.py` | Offline-tested probe, IBVS, compliant insert, jam-retract-retry, and seat-and-lock skills |
| `rua_orchestrator.py` | High-level state machine orchestrating RUA insertion skills |
| `replay_bench.py` | Offline replay benchmark validating recorded episodes (9/9 gates) |
| `live_*.py` | Earlier live experimental scripts (`coaxial_align`, `recover_standoff`, `face_home_insert`, `visual_force_insert`, `qwen_grounding_align`) |
| `tests/` | Offline unit test suite (`test_stage0_offline.py`, `test_vla_prealign.py`, `test_tools.py`) — **29/29 PASS** |

---

## Quick Start & Unified Selector Interface

### 1. Pre-Collection Check & Dataset Audit
```powershell
.\g1.ps1 preflight            # 6-point read-only hardware/software check (add --skip-cam when offline)
.\g1.ps1 audit-data           # Inspect all teleop_ep_* episodes under g1_auto_grasp/runs
```

### 2. Standalone Pre-Alignment (Auto-Syncs Leader G1 When Online)
```powershell
# Interactive Chinese menu
.\g1.ps1 prealign --interactive

# Scheme 1: pure geometry (fast, no LLM)
.\g1.ps1 prealign --mode geom --gap-mm 25 --rand-pos-mm 12 --rand-ang-deg 4

# Scheme 2: autonomous Qwen3-VL (plug-agnostic default prompts)
.\g1.ps1 prealign --mode qwen --gap-mm 25 --rand-pos-mm 12 --rand-ang-deg 4

# Scheme 2 with custom connector descriptions (zero code edits for USB-C / RJ45 / XT60)
.\g1.ps1 prealign --mode qwen `
  --left-desc "the power port block on the left" `
  --right-desc "the XT60 connector on the right" `
  --slot-desc "the yellow XT60 female socket opening"
```

### 3. Dual-G1 VLA Data Collection Integration (`[P]` or voice `"自动预对准"`)
```powershell
.\g1.ps1 dual-collect -PrealignMode geom -PrealignRandMm 12 -PrealignRandDeg 4
.\g1.ps1 dual-collect -PrealignMode qwen -PrealignRandMm 12 -PrealignRandDeg 4
```

### 4. Python API
```python
from g1_rua.vla_prealign_reset import config_from_mode, run_prealign

cfg = config_from_mode("qwen", gap_mm=25.0, rand_pos_mm=12.0, rand_ang_deg=4.0)
res = run_prealign(gw, cfg=cfg)
```

### 5. Run Offline Unit Tests
```powershell
python -m unittest discover -s tests -v
```

---

## Hardware Safety Invariants

1. **Never** call `/arm/release` while arms are raised; always terminate motion with `/arm/hold`.
2. **Never** bypass `HeldEnvelopeChecker` (28 cm held-object envelope + 4 cm safety margin; only 3 cm upward-only escape when strictly exiting the table zone).
3. **Never** send `/hand/cmd` during arm pre-alignment or insertion trajectories.
4. **Never** hardcode USB camera indices (use `PersistentWristPool` VID/PID auto-binding).
5. **Never** commit credentials, passwords, or raw `.npy` / `outputs/runs/` dumps.

---

## Full Chronological Implementation Log

For the complete engineering narrative — including every empirical Qwen3-VL failure mode, root-cause discovery, safety fix, and benchmark — see [docs/IMPLEMENTATION_LOG.md](docs/IMPLEMENTATION_LOG.md).
