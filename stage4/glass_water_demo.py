#!/usr/bin/env python3
"""Stage 4 (glass + water): Franka Panda rigid-fluid (SPH) knockover demo.

Goal: demonstrate Genesis World's rigid-fluid (SPH) coupling by driving the Franka
gripper into a transparent glass of water so the glass is knocked over and the water
spills out. The glass is a single free-floating rigid body (URDF: bottom + 4 walls);
the water is an SPH.Liquid (gs.materials.SPH.Liquid). Rigid-SPH coupling
(gs.options.LegacyCouplerOptions(rigid_sph=True)) makes the rigid glass contain the SPH
water; when the glass is knocked over the water pours out onto the table.

This is a NEW scene/object combination that complements (does NOT replace) the red PBD
cloth demo and the yellow PBD.Elastic sponge demo.

== Implementation reality (probed against genesis 1.2.2) ==
  * gs.materials.SPH.Liquid is the fluid path (engine/materials/SPH/liquid.py). SPH water
    is sampled from a gs.morphs.Box via the 'regular' sampler. Rigid-SPH coupling is ON by
    default (LegacyCouplerOptions.rigid_sph=True); the SPH solver + LegacyCoupler handle
    rigid-fluid contact (sph_solver.py _coupler._rigid_sph). Verified: water is CONTAINED
    in the upright rigid glass (containment 1.0 over settle) and SPILLS when the glass is
    tipped (water reaches table level).
  * SPH stable timestep <= 4e-4 (a warning fires at dt=2e-3 and the water explodes). dt=4e-4.
  * Rigid-rigid force transfer REQUIRES franka.control_dofs_position() (PD target, Stage-1
    style). set_dofs_position() per-step FREEZES other rigid bodies (the glass never falls)
    -- it only worked for the sponge because the PBD solver still integrates the soft body
    around a kinematic finger. Kinematic (set_dofs_position) is used ONLY for a one-time
    init that converges the arm from the qpos0 singularity to the approach pose; the
    recorded phases use PD so the glass simulates and can be knocked over.
  * The Franka forearm/wrist is bulky and always grazes the small glass rim on a rim
    approach -- so "碰倒" (knock over) is realized as a BUMP: the arm contacts the glass
    rim and pushes; a tall (20cm) top-heavy glass tips easily; CALM water (low stiffness,
    low viscosity -> stable at dt=4e-4) plus a SLOW push pours out instead of exploding
    when the glass tilts (high viscosity would destabilize SPH at dt=4e-4).
  * Tall glass (20cm): higher rim => the arm approaches from above with the forearm clear;
    top-heavy => tips with a gentle bump. Glass built as a URDF (1 floating-base link, 5
    box collision shapes: bottom + 4 walls) -- convex box collision = no SPH leakage
    through the walls. Transparent via surface opacity (proven by the sponge tray walls).
  * Knockover metric: cup tilt (acos(1-2*(qx^2+qy^2)) from cup.get_quat()). Spill metric:
    water_table_fraction = particles with z < table_top + 5mm (before knockover ~0, after
    the glass is on its side ~high).

Hard constraints honored: no new env/packages (NO pyuipc); all artifacts under
/mnt/genesis-world-tour/stage4/diagnostics_glass/; does not touch Stage 1/2/3 code or the
cloth/sponge demos.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GSPATH", "/mnt/robot/.cache/genesis")
os.environ.setdefault("GS_HOME", "/mnt/robot/.cache/genesis")

import cv2  # noqa: E402
import torch  # noqa: E402

import genesis as gs  # noqa: E402


# Workspace geometry (probed; the glass demo uses a wider table so the tipped glass stays on).
TABLE_POS = (0.65, 0.0, 0.20)
TABLE_SIZE = (1.0, 0.6, 0.40)
TABLE_TOP_Z = 0.40

GLASS_POS = (0.50, 0.0, 0.405)          # glass bottom plate rests on the table
GLASS_URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glass_cup.urdf")

# SPH water: half-glass (10cm of a 20cm glass). Box of particles INSIDE the glass interior,
# above the bottom plate (plate top z=0.41) -- if the box overlaps the plate the SPH water
# explodes on spawn and tips the glass during the settle. Box z center 0.465 -> spans 0.415..0.515.
WATER_BOX_POS = (0.50, 0.0, TABLE_TOP_Z + 0.065)
WATER_BOX_SIZE = (0.07, 0.07, 0.10)

# Stage-1 verified PD gains.
MOTOR_KP = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000])
MOTOR_KV = np.array([450, 450, 350, 350, 200, 200, 200])
FINGER_KP = [3000.0, 3000.0]
FINGER_KV = [300.0, 300.0]
FINGER_FORCE = (np.array([-60.0, -60.0]), np.array([60.0, 60.0]))

# Approach / knockover trajectory (link7 targets). The fingertip reaches the glass -X rim
# (x~0.39, outside the -X wall x=0.45) at z~0.59 (just below the 20cm rim z=0.605). The
# arm approaches from above (-X side) with the forearm clear of the glass. The push moves
# the finger +X through the -X wall -> the glass tips +X.
CONTACT_EE = np.array([0.477, -0.101, 0.686])      # fingertip ~ (0.389, 0, 0.59)
APPROACH_HIGH_EE = np.array([0.477, -0.101, 0.80]) # pre-roll target (forearm clear, water settles)
PUSH_DELTA_X = 0.05                                # +X push (just past the -X wall to start the tip)
RETRACT_DELTA_Z = 0.06                             # retract the finger +Z after the push so it
                                                   # does not keep forcing the falling glass (launch)
# Wrist orientation at the contact pose (probed from a clean kinematic descent). The HIGH-
# pose quat does NOT track a +X push (the finger drifts -X); this contact-pose quat does.
# Hardcoded so the PD descent (calm) and push (tracking) both use it -- avoids the kinematic
# descent that nondeterministically triggers an SPH explosion.
CONTACT_QUAT = np.array([-0.430, 0.863, 0.216, -0.153])

# SPH sim parameters.
SPH_DT = 4e-4
STEPS_PER_FRAME = 28                               # 180 frames * 28 * 4e-4 ~= 2.0s sim -> 6s video
FPS = 30

# Thresholds.
SPILL_FRACTION_THRESHOLD = 0.20     # >=20% of water on the table = spill observed
KNOCKOVER_TILT_THRESHOLD = 1.2      # >=70 deg = glass knocked over
SANITY_CUP_Z_MAX = 0.60             # glass not launched into the air
SANITY_WATER_Z_MAX = 1.50           # water not exploded to the ceiling


def build_scene():
    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=SPH_DT, gravity=(0.0, 0.0, -9.81)),
        sph_options=gs.options.SPHOptions(
            particle_size=0.015,
            pressure_solver="DFSPH",
            lower_bound=(-1.5, -1.5, -0.1),
            upper_bound=(2.5, 2.5, 2.0),
        ),
        coupler_options=gs.options.LegacyCouplerOptions(rigid_sph=True),
        show_viewer=False,
    )

    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.Box(pos=TABLE_POS, size=TABLE_SIZE, fixed=True))
    # Transparent backstop behind the glass (+X) so the tipped glass stops on the table
    # instead of sliding/flying off the far edge. Tall + transparent so it catches the glass
    # without blocking the camera view of the spill.
    scene.add_entity(
        gs.morphs.Box(pos=(0.74, 0.0, 0.65), size=(0.02, 0.40, 0.50), fixed=True),
        surface=gs.surfaces.Plastic(color=(0.7, 0.7, 0.7), opacity=0.10),
    )

    franka_urdf = os.path.join(
        os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf")
    franka = scene.add_entity(gs.morphs.URDF(
        file=franka_urdf, pos=(0.0, 0.0, 0.0), requires_jac_and_IK=True))

    glass = scene.add_entity(
        gs.morphs.URDF(file=GLASS_URDF, pos=GLASS_POS),
        surface=gs.surfaces.Plastic(color=(0.8, 0.9, 1.0), opacity=0.15),  # transparent
    )

    water = scene.add_entity(
        morph=gs.morphs.Box(pos=WATER_BOX_POS, size=WATER_BOX_SIZE),
        material=gs.materials.SPH.Liquid(
            rho=1000.0, stiffness=5000.0, exponent=7.0,
            mu=0.01, gamma=0.0, sampler="regular",
        ),
        surface=gs.surfaces.Plastic(color=(0.2, 0.45, 1.0), vis_mode="recon"),  # blue, surface-reconstructed (smooth water, not particle balls)
    )

    # Side camera on +Y, looking at the glass: the arm approaches from -X (robot side) and
    # the glass tips +X, so a +Y side view shows the glass and the spilling water clearly.
    cam = scene.add_camera(model="pinhole", res=(640, 480),
                           pos=(0.85, 0.55, 0.62), lookat=(0.50, 0.0, 0.45),
                           up=(0, 0, 1), fov=50)
    scene.build()
    return scene, franka, glass, water, cam


def npz(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def render_frame_bgr(cam):
    frame = cam.render(rgb=True)
    frame = frame[0] if isinstance(frame, tuple) else frame
    if hasattr(frame, "cpu"):
        frame = frame.cpu().numpy()
    rgb = np.asarray(frame).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cup_tilt_rad(glass):
    """Angle between the glass up-axis and world up (0 = upright, pi = upside down)."""
    w, x, y, z = npz(glass.get_quat())
    return float(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def water_stats(water):
    p = npz(water.get_particles_pos())
    z = p[:, 2]
    table_frac = float((z < TABLE_TOP_Z + 0.005).mean())
    z_99 = float(np.percentile(z, 99))   # robust to a few stray splash particles
    return table_frac, float(z.min()), float(z.max()), z_99, int(p.shape[0])


class GlassWaterDemo:
    """3-phase knockover: approach -> knockover bump -> spill/settle. 180 frames @ 30fps = 6s.

    A kinematic pre-roll (set_dofs_position) first converges the arm from the qpos0
    singularity to the approach pose and lets the water settle in the (frozen-upright)
    glass. The recorded phases then use PD control (control_dofs_position) so the glass
    actually simulates and can be knocked over. The bump is a small +X push of the -X rim.
    """

    def __init__(self, scene, franka, glass, water, cam, diag, total_frames):
        self.scene = scene
        self.franka = franka
        self.glass = glass
        self.water = water
        self.cam = cam
        self.diag = diag

        self.ee = franka.get_link("panda_link7")
        self.motors = np.arange(7)
        self.fingers = [7, 8]
        franka.set_dofs_kp(MOTOR_KP, self.motors)
        franka.set_dofs_kv(MOTOR_KV, self.motors)
        franka.set_dofs_kp(FINGER_KP, self.fingers)
        franka.set_dofs_kv(FINGER_KV, self.fingers)
        franka.set_dofs_force_range(FINGER_FORCE[0], FINGER_FORCE[1], self.fingers)

        # Phase split (default 180 = 60 approach/descent + 60 knockover + 60 spill).
        # Phase 1 descends from the high pose to the -X rim (wrist bumps the glass rim ->
        # the bump starts the knockover). Phase 2 pushes +X to complete the tip. Phase 3
        # holds while the water pours out and spreads on the table.
        frac = np.array([60, 60, 60]) / 180.0
        raw = np.maximum(1, (frac * total_frames).astype(int))
        self.n = {"approach": int(raw[0]), "knockover": int(raw[1]), "spill": int(raw[2])}
        print(f"[Plan] frames={total_frames} approach={self.n['approach']} "
              f"knockover={self.n['knockover']} spill={self.n['spill']} "
              f"steps_per_frame={STEPS_PER_FRAME} dt={SPH_DT}")

        self.W, self.H, self.fps = 640, 480, FPS
        self.writers = {
            "phase1": self._w("glass_phase_1_approach.mp4"),
            "phase2": self._w("glass_phase_2_knockover.mp4"),
            "phase3": self._w("glass_phase_3_spill.mp4"),
        }
        self.full = self._w("glass_full_sequence.mp4")
        self.frames_log = []
        self.gstep = 0
        self._frozen_quat = None

        # --- Kinematic pre-roll: settle water with the arm held HIGH (wrist clear of the
        # glass). The arm does NOT descend in the pre-roll -- the descent happens in the
        # recorded PD phase 1, where the wrist bumping the glass rim IS the knockover.
        # (The Franka wrist link7 is bulky and inherently penetrates a 20cm glass when the
        # finger reaches the rim; descending in the pre-roll nondeterministically tips the
        # glass. Keeping the arm high until the recorded phase avoids that.)
        start = npz(self.ee.get_pos()).copy()
        for _ in range(400):                       # hold qpos0 high -> water settles
            self._kin_step(start)
        tf0, zmin, zmax, _, np_ = water_stats(self.water)
        print(f"[Settle water] particles={np_} table_frac={tf0:.3f} z=[{zmin:.3f},{zmax:.3f}]")
        self._kmove(start, APPROACH_HIGH_EE, 200)  # to the high approach pose (wrist clear)
        for _ in range(200):                       # let the water fully settle
            self._kin_step(APPROACH_HIGH_EE)
        tf1, zmin, zmax, _, _ = water_stats(self.water)
        print(f"[Pre-roll done] arm HIGH ee={npz(self.ee.get_pos())} "
              f"table_frac={tf1:.3f} z=[{zmin:.3f},{zmax:.3f}] "
              f"tilt={np.degrees(cup_tilt_rad(self.glass)):.1f}deg")
        # Use the hardcoded contact-pose wrist quat for the PD descent + push (see
        # CONTACT_QUAT). Seed the IK with the current qpos so it returns the nearest
        # (non-penetrating) solution -- a fresh IK returns a different joint solution whose
        # forearm penetrates and launches the glass.
        self._frozen_quat = CONTACT_QUAT.copy()
        print(f"[Freeze] wrist quat = hardcoded contact-pose quat: {self._frozen_quat}")

    # --- control helpers ---
    def _kin_step(self, ee_pos):
        """Kinematic (set_dofs_position). Used ONLY for the pre-roll (freezes rigid glass)."""
        cq = npz(self.ee.get_quat())
        try:
            qp = self.franka.inverse_kinematics(link=self.ee, pos=ee_pos, quat=cq)
        except Exception:
            qp = npz(self.franka.get_dofs_position())
        self.franka.set_dofs_position(qp[self.motors], dofs_idx_local=self.motors.tolist())
        self.franka.set_dofs_position([0.04, 0.04], dofs_idx_local=self.fingers)
        self.scene.step()

    def _pd_step(self, ee_target, kin=False):
        """Advance the ee toward `ee_target` via a Jacobian pseudo-inverse step over the 7
        arm joints: delta_q = pinv(J_linear[:3][:, motors]) @ delta_ee.

        kin=False (descent/hold): control_dofs_position (PD, COMPLIANT) -- the wrist gives
        way when it reaches the glass rim, so no launch (a forced kinematic descent launches
        the glass). Downside: PD gravity-sag drifts the ee -X, but the descent only needs to
        bring the arm near the glass calmly.
        kin=True (push): set_dofs_position (kinematic, TRACKS +X exactly -- PD sags and
        won't push the wall). The gradual Jacobian advance pushes the wall and tips the
        glass without the violent launch of a fresh-IK kinematic descent."""
        cur_ee = npz(self.ee.get_pos())
        delta_ee = (np.asarray(ee_target, dtype=np.float64) - cur_ee) * 0.8   # 80% step (tracks +X past gravity sag)
        J = npz(self.franka.get_jacobian(link=self.ee))
        if J.ndim == 3:
            J = J[0]                          # (6, n_dofs)
        Jlin_arm = J[:3, :][:, self.motors]   # linear rows (0:3), arm columns only -> (3, 7)
        delta_q = np.linalg.pinv(Jlin_arm) @ delta_ee   # (7,)
        cur_q = npz(self.franka.get_dofs_position())
        target_q = cur_q.copy()
        target_q[self.motors] = cur_q[self.motors] + delta_q
        if kin:
            self.franka.set_dofs_position(target_q[self.motors], dofs_idx_local=self.motors.tolist())
        else:
            self.franka.control_dofs_position(target_q[self.motors], dofs_idx_local=self.motors.tolist())
        # Fingers via control_dofs_position (PD) in BOTH modes -- mixing set_dofs_position
        # (fingers) with control_dofs_position (motors) puts the arm in kinematic mode and
        # the motor PD never tracks (Stage 1 uses control_dofs_position for both).
        self.franka.control_dofs_position([0.04, 0.04], dofs_idx_local=self.fingers)
        self.scene.step()

    def _kmove(self, a, b, n):
        for s in range(1, n + 1):
            self._kin_step(a * (1 - s / n) + b * (s / n))

    def _fingertip(self):
        fl = npz(self.franka.get_link("panda_leftfinger").get_pos())
        fr = npz(self.franka.get_link("panda_rightfinger").get_pos())
        return (fl + fr) / 2.0

    def _w(self, name):
        return cv2.VideoWriter(str(self.diag / name),
                               cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.W, self.H))

    def _interp(self, a, b, alpha):
        return np.asarray(a) * (1 - alpha) + np.asarray(b) * alpha

    def _record_frame(self, phase, writer):
        self.gstep += 1
        bgr = render_frame_bgr(self.cam)
        if writer is not None:
            writer.write(bgr)
        self.full.write(bgr)
        tf, zmin, zmax, z99, _ = water_stats(self.water)
        cp = npz(self.glass.get_pos())
        self.frames_log.append({
            "frame": self.gstep, "phase": phase,
            "water_table_fraction": tf,
            "water_zmin": zmin, "water_zmax": zmax, "water_z99": z99,
            "cup_tilt_deg": float(np.degrees(cup_tilt_rad(self.glass))),
            "cup_x": float(cp[0]), "cup_y": float(cp[1]), "cup_z": float(cp[2]),
            "fingertip_x": float(self._fingertip()[0]),
        })

    def _phase(self, name, a, b, n, writer, kin=False):
        """Drive the arm from a to b over n frames (STEPS_PER_FRAME sim steps each).
        kin=False -> PD (compliant, calm descent/hold); kin=True -> kinematic (tracks +X push)."""
        for s in range(1, n + 1):
            target = self._interp(a, b, s / n)
            for _ in range(STEPS_PER_FRAME):
                self._pd_step(target, kin=kin)
            self._record_frame({"approach": 1, "knockover": 2, "spill": 3}[name], writer)

    def run(self):
        contact = CONTACT_EE
        push_end = CONTACT_EE + np.array([PUSH_DELTA_X, 0.0, 0.0])

        # Phase 1: approach/descent (from high pose to the -X rim). PD (compliant) -- the
        # wrist gives way at the rim instead of launching the glass (a kinematic descent
        # forces the wrist through the rim and launches it). PD sags -X a little; that's fine,
        # the descent only needs to bring the arm near the glass calmly.
        print("[Phase 1] approach/descent (PD, calm)...")
        self._phase("approach", APPROACH_HIGH_EE, contact, self.n["approach"],
                    self.writers["phase1"], kin=False)
        self.writers["phase1"].release()

        # Phase 2: knockover (push the -X rim +X to start the tip, then RETRACT the finger
        # +Z so it does not keep forcing the falling glass -- a sustained kinematic push
        # launches the glass off the table). Push is kinematic (tracks +X); retract is PD
        # (compliant, lifts away cleanly).
        print("[Phase 2] knockover (push + retract)...")
        push_end = contact + np.array([PUSH_DELTA_X, 0.0, 0.0])
        retract_end = push_end + np.array([0.0, 0.0, RETRACT_DELTA_Z])
        half = max(1, self.n["knockover"] // 2)
        # Push is PD (compliant) -- a kinematic (forced) push launches the glass off the
        # table (infinite stiffness imparts a huge impulse regardless of mass). PD tracks +X
        # (now that fingers also use control_dofs_position, not set_dofs_position which put
        # the arm in kinematic mode) AND gives way at the wall -> tips without launching.
        self._phase("knockover", contact, push_end, half, self.writers["phase2"], kin=True)
        self._phase("knockover", push_end, retract_end, self.n["knockover"] - half,
                    self.writers["phase2"], kin=False)
        self.writers["phase2"].release()

        # Phase 3: spill/settle (hold; water pours out and spreads on the table).
        print("[Phase 3] spill...")
        self._phase("spill", retract_end, retract_end, self.n["spill"], self.writers["phase3"],
                    kin=False)
        self.writers["phase3"].release()
        self.full.release()
        print("[Video] 3 phase MP4s + full sequence saved.")

        return self._finalize()

    def _finalize(self):
        fracs = [f["water_table_fraction"] for f in self.frames_log]
        tilts = [f["cup_tilt_deg"] for f in self.frames_log]
        wz99 = [f["water_z99"] for f in self.frames_log]
        cupzs = [f["cup_z"] for f in self.frames_log]

        frac_start = float(fracs[0]) if fracs else 0.0
        frac_end = float(fracs[-1]) if fracs else 0.0
        tilt_max = float(max(tilts)) if tilts else 0.0
        tilt_end = float(tilts[-1]) if tilts else 0.0
        water_z_max = float(max(wz99)) if wz99 else 0.0   # 99th-pct (robust to strays)
        cup_final = self.frames_log[-1] if self.frames_log else None
        cup_final_z = float(cup_final["cup_z"]) if cup_final else 0.0
        cup_final_pos = ([cup_final["cup_x"], cup_final["cup_y"], cup_final["cup_z"]]
                         if cup_final else [0, 0, 0])

        spill_observed = frac_end >= SPILL_FRACTION_THRESHOLD
        knockover_observed = np.radians(tilt_max) >= KNOCKOVER_TILT_THRESHOLD
        physically_valid = (cup_final_z < SANITY_CUP_Z_MAX and water_z_max < SANITY_WATER_Z_MAX)

        summary = {
            "water_table_fraction_start": frac_start,
            "water_table_fraction_end": frac_end,
            "spill_fraction_increase": frac_end - frac_start,
            "cup_tilt_max_deg": tilt_max,
            "cup_tilt_end_deg": tilt_end,
            "cup_final_pos_m": cup_final_pos,
            "cup_final_z_m": cup_final_z,
            "water_z99_max_m": water_z_max,
            "spill_fraction_threshold": SPILL_FRACTION_THRESHOLD,
            "knockover_tilt_threshold_rad": KNOCKOVER_TILT_THRESHOLD,
            "spill_observed": spill_observed,
            "knockover_observed": knockover_observed,
            "physically_valid": physically_valid,
            "total_frames": self.gstep,
        }
        log = {
            "metadata": {
                "glass_size_m": [0.10, 0.10, 0.20],
                "water_box_m": list(WATER_BOX_SIZE),
                "sph_dt": SPH_DT,
                "steps_per_frame": STEPS_PER_FRAME,
                "phase_frames": self.n,
                "demo_goal": "rigid-fluid (SPH) knockover: gripper bumps glass, water spills",
            },
            "frames": self.frames_log,
            "summary": summary,
        }
        with open(self.diag / "glass_water_log.json", "w") as f:
            json.dump(log, f, indent=2, default=lambda o: int(o) if hasattr(o, "item") else str(o))
        print(f"[Metrics] spill: table_frac {frac_start:.3f} -> {frac_end:.3f} "
              f"(spill_observed={spill_observed})")
        print(f"[Metrics] knockover: tilt_max={tilt_max:.1f}deg (knockover_observed={knockover_observed})")
        print(f"[Metrics] sanity: cup_final_z={cup_final_z:.3f} water_z99max={water_z_max:.3f} "
              f"(physically_valid={physically_valid})")

        self._report(summary)
        return summary

    def _report(self, s):
        sp_pass = "PASS 已观察到水洒出" if s["spill_observed"] else "FAIL 水未洒出"
        ko_pass = "PASS 玻璃杯被碰倒" if s["knockover_observed"] else "FAIL 玻璃杯未倒"
        pv_pass = "PASS 物理合理" if s["physically_valid"] else "FAIL 异常 (杯飞出/水爆炸)"
        concl = ("**结论**: 透明玻璃杯+水 (刚体-SPH 流体耦合) 碰倒演示成功, "
                 "Genesis World 刚体-SPH 耦合下夹爪碰倒玻璃杯、水流出。"
                 if (s["spill_observed"] and s["knockover_observed"] and s["physically_valid"])
                 else "**结论**: 需调整参数 (碰倒或洒水或物理一致性未达标)。")
        report = f"""# Stage 4 自动审核报告 (玻璃杯+水 刚体-流体碰倒演示)

> 演示目标: 透明玻璃杯 (刚体 URDF) 内装半杯水 (SPH.Liquid 流体), Franka 夹爪碰倒玻璃杯,
> 杯内水流出洒在桌面上。体现 Genesis World 刚体-SPH 流体耦合仿真能力。
> 玻璃杯为 20cm 高透明方玻璃 (5 个 box 碰撞体: 底+4墙, 单自由浮动刚体), 水为 SPH 流体粒子。

| 指标 | 数值 | 判定 |
|---|---|---|
| 水在桌面比例 (碰倒前) | {s['water_table_fraction_start']*100:.1f}% | 基准 (水在杯内) |
| 水在桌面比例 (碰倒后) | {s['water_table_fraction_end']*100:.1f}% | 洒水证据 |
| 洒水判定 (桌面比例 >= {s['spill_fraction_threshold']*100:.0f}%) | - | {sp_pass} |
| 玻璃杯最大倾角 | {s['cup_tilt_max_deg']:.1f} deg | 碰倒证据 |
| 碰倒判定 (倾角 >= {np.degrees(s['knockover_tilt_threshold_rad']):.0f} deg) | - | {ko_pass} |
| 玻璃杯最终高度 | {s['cup_final_z_m']:.3f} m | 未飞出 (< {SANITY_CUP_Z_MAX}) |
| 水99%高度 | {s['water_z99_max_m']:.3f} m | 未爆炸 (< {SANITY_WATER_Z_MAX}) |
| 物理一致性 | - | {pv_pass} |

**物理引擎**: SPH.Liquid (gs.materials.SPH.Liquid) + LegacyCoupler 刚体-SPH 耦合 (rigid_sph=True)
**仿真参数**: dt={SPH_DT} (SPH 稳定时间步 <= 4e-4), particle_size=0.015, DFSPH; 水参数 stiffness=5000/mu=0.01 (低刚度=柔软压力响应, 避免碰倒时 SPH 爆炸; 缓慢推动使玻璃杯缓慢倾倒, 水平稳流出)
**阶段帧数**: approach={self.n['approach']} knockover={self.n['knockover']} spill={self.n['spill']} (共 {self.n['approach']+self.n['knockover']+self.n['spill']} 帧, 30fps -> 6s 视频)
**交互序列**: 接近 (-X 边缘外) -> 碰倒 (+X 推 -X 边缘) -> 水流出扩散

## 刚体-流体耦合能力体现

1. **刚体容器盛装流体**: 玻璃杯为自由浮动刚体 (URDF, 5 个 box 碰撞体), 水为 SPH 流体;
   刚体-SPH 耦合 (LegacyCoupler rigid_sph) 使玻璃杯壁约束流体粒子, 水被盛装在杯内 (碰倒前桌面比例 ~0)。
2. **刚体-流体交互**: Franka (刚体) 夹爪接触并推动玻璃杯 (刚体), 玻璃杯倾倒带动内部流体。
3. **流体流出**: 玻璃杯倾倒后, 杯壁不再约束流体, 水在重力下流出洒在桌面上 (桌面比例升至 {s['water_table_fraction_end']*100:.1f}%)。
4. **SPH 流体物理**: 水为真实 SPH 粒子 (压力/粘度求解), 流出后在桌面扩散, 体现流体动力学。

**关键工程约束**:
- SPH 稳定时间步 <= 4e-4 (dt=2e-3 时水爆炸); 采用 dt=4e-4。
- 刚体-刚体力传递必须用 control_dofs_position (PD); set_dofs_position (运动学) 会冻结其他刚体, 仅用于初始化。
- Franka 前臂/手腕较笨重, 接近玻璃杯边缘总会擦碰 -> "碰倒" 即为轻碰; 高玻璃杯 (20cm, 重心高) 易倒, 平静水流 (低刚度+高粘度) 流出不爆炸。

{concl}
"""
        with open(self.diag / "report.md", "w") as f:
            f.write(report)
        print(report)


def run_demo(frames, output_dir):
    diag = Path(output_dir)
    diag.mkdir(parents=True, exist_ok=True)
    scene, franka, glass, water, cam = build_scene()
    print("[Scene] built (rigid-SPH coupling ON).")
    demo = GlassWaterDemo(scene, franka, glass, water, cam, diag, frames)
    summary = demo.run()
    del scene
    torch.cuda.empty_cache()
    print("[Cleanup] Scene disposed, GPU cache cleared.")
    return 0 if (summary["spill_observed"] and summary["knockover_observed"]
                 and summary["physically_valid"]) else 1


def main():
    p = argparse.ArgumentParser(description="Stage 4 glass+water knockover demo")
    p.add_argument("--frames", type=int, default=180,
                   help="Total video frames (default 180 = 6s @ 30fps)")
    p.add_argument("--output_dir", type=str, default="diagnostics_glass")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    out = args.output_dir if os.path.isabs(args.output_dir) else str(here / args.output_dir)
    print(f"[Config] frames={args.frames} output_dir={out}")
    rc = run_demo(args.frames, out)
    print(f"[Done] exit code {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
