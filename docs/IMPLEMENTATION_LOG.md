# Implementation Log — G1 Bimanual RUA & Autonomous Visual Pre-Alignment

This document records the complete, factual chronological engineering process for building the **Unitree G1-29 + Dual Inspire RH56DFQ** RUA insertion and autonomous VLA pre-alignment stack under `d:\Antigravity\g1_rua\`.

---

## Phase 0 — Offline Safety & Skill Stack

**Goal**: Build a verifiable, hardware-safe RUA foundation without modifying the existing VLA data-collection codebase (`g1_auto_grasp/`).

- Implemented `safety_bridge.py`:
  - `HeldEnvelopeChecker`: wraps `EnvCollisionChecker` with an extended **28 cm held-object radius** and 4 cm safety margin.
  - `SafeRobotBridge`: clamps velocity/step size during insertion, blocks `/hand/cmd` during arm motion, provides no `/arm/release` method, and forces `/arm/hold` on timeout or exit.
- Implemented `force_observer.py`: classifies free-space, contact, jam, slip, and seated states from RH56DFQ force sensors.
- Implemented `vision_align.py`, `bimanual_skills.py`, `rua_orchestrator.py`, and `replay_bench.py`.
- **Verification**:
  - `replay_bench.py` passed **9/9 replay gates** on recorded teleop episodes (preview: `docs/assets/stage0_replay_strip.jpg`).
  - `tests/test_stage0_offline.py` passed **14/14 unit tests**.

---

## Phase 1 — Pure-Local 3D Coaxial Alignment & Live Insertion Pivot

**Goal**: Solve bimanual USB-A mating using local D435i RGB-D + wrist cameras + IK.

- Early attempts revealed a **`22.9°` 3D coaxial misalignment** caused by hand-eye calibration pitch error.
- Solved via **camera-frame 3D RANSAC charger top-plane + 3D blue U-disk PCA** (invariant to hand-eye pitch error) combined with a **dual-arm rotation split** (`live_coaxial_align.py`), converging to **`0.50°–2.38°`** coaxial error.
- Live insertion scripts (`live_face_home_insert.py`, `live_visual_force_insert.py`) drove the male USB-A plug within **`~2–3 mm`** of the charger slot opening (verified visually via user close-up photograph).
- **Decision Pivot**: Per user request, stopped hard-contact insertion trials and pivoted the alignment engine into a **zero-contact, repeatable auto pre-alignment reset** (`vla_prealign_reset.py`) to dramatically reduce operator workload during VLA data collection, with optional domain randomization (`--rand-pos-mm`, `--rand-ang-deg`).
- Saved verified session anchor in `outputs/prealign_anchor.json` (`rel_pinch = [-15.9, -162.0, -42.0] mm`).
- Integrated opt-in hooks into `g1_auto_grasp/`: hotkey `[P]`, voice phrase `"自动预对准"` / `"自动对准"`, `g1.ps1 prealign`, `g1.ps1 save-prealign`, and `start_dual_g1_collect.ps1` parameters (zero breaking changes to default teleop or recording schema).

---

## Phase 2 — Empirical Audit of Local Qwen3-VL 4B (`qwen3-vl:4b-instruct`)

**Goal**: Evaluate whether a local 4B VLM (`http://127.0.0.1:11434`, RTX 4060 Laptop GPU, `1.0–2.4 s/frame`) can autonomously perform visual pre-alignment.

### Verified Failure Modes (What Failed & Why)
1. **Boolean / qualitative state hallucinations**: Qwen3-VL 4B hallucinated `inserted: true` on **3/4 un-inserted frames**, and occasionally produced the opposite qualitative motion direction.
2. **Male plug-tip grounding hallucination**: When asked to locate `plug_tip` in `right_wrist`, the model boxed a shiny metal finger-joint screw at `(1212, 216)`.
3. **Male plug confused with female slot**: Without spatial filtering, Qwen sometimes returned a bounding box centered on the silver USB-A plug itself.
4. **Head-view robot-part swallowing**: Prompting `"socket/charger body held by the robot's LEFT hand"` caused Qwen to include the **black left wrist camera and thumb** inside `left_object_bbox`, and the **right fingers** inside `right_object_bbox`.
5. **Noisy 2D-box depth PCA rotations (Stage B)**: Running 3D PCA on partial top-edge depth clusters inside Qwen's 2D boxes yielded noisy coaxial angles (`24.18° → 33.97° → 40.4°`), tilting the charger away from `-Y` and hiding the slot from `right_wrist`.
6. **Conservative `null` outputs**: Allowing `"or null"` in the head JSON prompt caused Qwen3-VL 4B to conservatively return `null` for both objects across 3/3 valid frames.

---

## Phase 3 — Engineering Fixes & Unattended Real-Robot Verification

1. **Anti-Hallucination Right-Wrist `slot-only` Grounding**:
   - Never ask Qwen for `plug_tip` or boolean `inserted`.
   - Fix the rigid male plug exclusion circle (`PLUG_CENTER_PX = (1015, 600)`, `PLUG_EXCLUSION_RADIUS_PX = 42 px`) and target crosshair (`TARGET_SLOT_PX = (965, 545)`).
   - Initial live test from a near-facing pose converged in **1 step**: `212.2 px → 7.4 px` (`1.08–2.16 s/frame`).
2. **Starting Truly from `READY_ARM_14` (`--no-anchor`)**:
   - At `READY_ARM_14`, the charger slot points straight UP (`docs/assets/ready_head.jpg`) and `right_wrist` sees only the torso/corner (`docs/assets/ready_rw.jpg`).
   - Added `_compute_generic_facing_q14`: borrows **only** macro facing wrist orientations from `prealign_anchor.json` and places hands at a **symmetric unaligned pose** (`dX=0, dZ=0, dY=180 mm`) via `READY_OVER_HIGH_14` (never copies aligned XYZ offsets!).
3. **Fixing Head Prompt & Table-Margin Block**:
   - Switching `roi_y0 = 0` and excluding robot arm / wrist camera / fingers immediately produced tight boxes (`1.50–1.58 s`).
   - Skipping Stage B PCA rotation under `detector="qwen"` prevented tilting the charger away from `-Y`.
   - Single-arm Stage C drop (`dz = -45 mm`) hit `hand_0.16_hits_table(-0.002m)`; splitting `dz` **50/50 across both arms** (`L +22.5 mm, R -22.5 mm`) cleared the safety envelope (`+13.0 mm`).
   - First end-to-end run from `READY_ARM_14` converged monotonically `375.1 → 291.2 → 185.1 → 109.2 px`, stopping cleanly at the right-arm joint-limit margin guard (`mR = 0.046 < 0.05`).
4. **Dual-Arm Cooperative Split for Stage C2 & Stage D + Unified Mode Selector**:
   - Updated Stage C2 to try cooperative splits `r_right in (0.5, 1.0, 0.0)` and Stage D domain randomization to try `r_right in (1.0, 0.5)` over 10 trials with hard no-contact floor `dY >= 158 mm` and retract-only axial randomization (`rs <= 0`).
   - Added unified `config_from_mode()` factory (`geom`, `qwen`, `qwen-fast`), CLI `--mode` / `--interactive`, and `-PrealignMode` in `start_dual_g1_collect.ps1`.
   - **3/3 Unattended Live Verification Runs from `READY_ARM_14`** (`±12 mm / ±4°` randomization):
     - **`geom`**: `28.1 s`, `coax = 10.28°`, `gap = 31.7 mm`, rand `pos = [-5.43, -2.85, -7.73] mm`, `ang = [2.79, 3.29]°`. (Note: `to_anchor` hit 4 cm table margin so it refined in place via RANSAC; `coax_it2` stopped at `-0.000 m` table cushion.)
     - **`qwen #1`**: `43.0 s`, `319.8 → 230.8 → 138.7 → 62.4 → 37.0 px [COARSE_OK]`, rand `pos = [-2.61, +10.97, -1.23] mm`, `ang = [-0.29, +3.29]°`, final `coax = 8.00°`, `gap = 33.7 mm`.
     - **`qwen #2`**: `39.6 s`, `173.7 → 134.8 → 81.0 → 61.3 → 37.3 px [COARSE_OK]`, rand `pos = [-10.36, +6.96, -6.83] mm`, `ang = [-1.39, +1.56]°`, final `coax = 6.87°`, `gap = 36.1 mm`.
5. **1:1 Leader–Follower Pose Sync Fix**:
   - Pairwise collision audit across 30 transitions (`REST`, `READY`, `ANCHOR`, `GEOM`, `QWEN1`, `QWEN2`) revealed `_move_leader_direct` aborted on `READY → ANCHOR` and `READY → QWEN2` because `abduct_mid` grazed the torso box (`-0.011 m` / `-0.003 m`).
   - Added `READY_OVER_HIGH_14` 2-hop fallback and `tol_rad = 0.025` (`~1.4°`) — reducing failures from `2/30` to **`0/30`**.
   - Added `try_sync_leader_to_q14()` to standalone `vla_prealign_reset.py` (with `--follower-only` opt-out) and post-sync `max_diff_deg` reporting in `g1_leader_teleop.py`.
6. **Plug-Agnostic & Color-Agnostic Prompt Generalization**:
   - Removed all hardcoded `"white"`, `"blue"`, `"purple"`, and `"USB-A"` terms from default prompts.
   - Generalized `validate_slot_bbox` to accept any orientation/shape (`14 <= bw <= 220`, `14 <= bh <= 240`, `max(bw, bh) >= 28`) while still rejecting tiny screws (`14×20 px`).
   - Added CLI overrides `--left-desc`, `--right-desc`, `--slot-desc` and configurable `plug_center_px`, `plug_exclusion_radius_px`, `target_slot_px`.
   - Offline benchmark on real frames:
     - Head prompt: **4/4 exact hits** (`0.94–1.75 s`).
     - Wrist prompt: **2/3 exact hits** (`verify_qwen2_rw.jpg` `1.10 s`, `prealign_rw.jpg` `0.40 s` centered on `(982, 455)`); on occluded `verify_qwen1_rw.jpg`, the generic prompt drifted to a dark cavity at `(562, 324)` — demonstrating why `--slot-desc` remains available for heavily occluded or novel connectors.

---

## Phase 4 — Pre-Collection Tooling & Dataset Audit

- Created `preflight_collect.py` (`.\g1.ps1 preflight`): read-only 6-point check covering Follower/Leader gateways, USB wrist cameras, Ollama `qwen3-vl:4b-instruct`, config JSON files, and disk space.
- Created `audit_episodes.py` (`.\g1.ps1 audit-data`): validates `manifest.json`, `summary.json`, `events.jsonl`, 3-view balance, Hz, NaN/Inf joints, and force-sensor ranges across recorded episodes.
  - Audited 12 existing episodes under `g1_auto_grasp/runs/`: **8 PASS, 1 WARN, 3 FAIL** (automatically flagging 3 early incomplete runs).
- Synced updated `COMMANDS.md` to Windows Desktop.
- Verified with `py_compile`, PowerShell parser check, and **29/29 offline unit tests PASS**.
