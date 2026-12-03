"""Shared helpers for HW7 (locomotion control of the Dash humanoid).

Everything here is *given*: you never have to modify it. The notebook imports it with

    from dash_common import *

It loads the robot, and gives you

    state        body_state(), srb_state(), contact_points(), foot_pos(), ...
    the MPC      srb_jacobians()
    kinematics   contact_jacobians(), foot_jacobian(), foot_jdot_qdot()
    dynamics     get_M(), bias_force()
    a QP solver  solve_qp(H, g, C, lb, ub)
    a gait clock Gait
    rendering    DashViz, show_video

Conventions
-----------
* World frame: x forward, y left, z up. The robot starts facing +x.
* Legs are named 'L' and 'R'. Each foot is a LINE contact, modeled by two contact
  points: its heel and its toe. Forces are always ordered

      index 0: left heel   1: left toe   2: right heel   3: right toe

* All Jacobians are 3 x NV (or 5 x NV) with NV = 24 generalized velocities:
  6 for the floating base, then 18 joints. `LEG[side]` holds the 5 velocity
  indices of one leg, `ARMS` the 8 indices of the two arms.
"""
from __future__ import annotations

import os
import numpy as np
import mujoco

try:
    import osqp
    import scipy.sparse as sp
except ImportError as _e:
    raise ImportError(
        "HW7 needs the QP solver packages 'osqp' and 'scipy' (missing: " + str(_e.name) + ").\n"
        "Install them into the environment this notebook runs in, then restart the kernel:\n"
        "    %pip install osqp scipy            (in a notebook cell)\n"
        "    pip install -r requirements.txt    (in a terminal)") from None

# ---------------------------------------------------------------------------- #
# model
# ---------------------------------------------------------------------------- #
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = next(p for p in (os.path.join(_HERE, '..', 'DashHumanoid_Model'),
                             os.path.join(_HERE, '..', 'Dash', 'DashHumanoid_Model'),
                             os.path.join(_HERE, 'DashHumanoid_Model')) if os.path.exists(p))
MODEL = os.path.join(MODEL_DIR, 'dash_scene.xml')

m = mujoco.MjModel.from_xml_path(MODEL)
# reflected rotor inertia and joint damping of the geared motors (see dash_scene.xml)
m.dof_armature[6:] = 0.02
m.dof_damping[6:] = 0.40
d = mujoco.MjData(m)
_ds = mujoco.MjData(m)                        # scratch data for finite differences

NV = m.nv                                     # 24
DT = m.opt.timestep                           # 2 ms
GRAV = 9.81
TORSO = m.body('torso').id
MASS = float(m.body_subtreemass[TORSO])       # 40 kg
SIDES = ('L', 'R')
LEG = {'L': np.arange(6, 11), 'R': np.arange(15, 20)}     # hip yaw, roll, pitch, knee, ankle
ARMS = np.r_[11:15, 20:24]
_FOOT_BODY = {'L': m.body('l_foot').id, 'R': m.body('r_foot').id}
_FOOT_SITE = {'L': m.site('l_foot').id, 'R': m.site('r_foot').id}
HALF_FOOT = 0.0784                            # half length of the foot [m]: heel and toe are +-this from the sole center
TAU_LIM = m.actuator_ctrlrange[:, 1].copy()   # motor torque limits (18)
FLOOR = m.geom('floor').id


def reset():
    """Put the robot at rest in the `stance` keyframe."""
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.xfrc_applied[:] = 0
    mujoco.mj_forward(m, d)


def update():
    """Refresh all position- and velocity-dependent quantities of `d`.

    mj_step advances qpos and qvel but leaves the kinematics (positions, Jacobians)
    of the PREVIOUS state in `d`. Call this once at the start of every control step.
    """
    mujoco.mj_forward(m, d)


# ---------------------------------------------------------------------------- #
# small math
# ---------------------------------------------------------------------------- #
def Rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def skew(v):
    """Cross-product matrix: skew(a) @ b = a x b."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rpy_from_R(R):
    """Roll, pitch, yaw (ZYX Euler angles) of a rotation matrix."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]),
                     -np.arcsin(np.clip(R[2, 0], -1.0, 1.0)),
                     np.arctan2(R[1, 0], R[0, 0])])


# ---------------------------------------------------------------------------- #
# state
# ---------------------------------------------------------------------------- #
def com_jacobian():
    J = np.zeros((3, NV)); mujoco.mj_jacSubtreeCom(m, d, J, TORSO)
    return J


def body_state():
    """The 13-dimensional single-rigid-body state

        x = [roll, pitch, yaw,  px, py, pz,  wx, wy, wz,  vx, vy, vz,  g]

    rpy: orientation of the torso; p, v: center of mass of the WHOLE robot (world);
    w: angular velocity of the torso (world); g = 9.81 (a constant carried in the state).
    """
    R = d.xmat[TORSO].reshape(3, 3)
    com = d.subtree_com[TORSO]
    v = com_jacobian() @ d.qvel
    w = R @ d.qvel[3:6]                       # the free joint stores omega in the body frame
    return np.r_[rpy_from_R(R), com, w, v, GRAV]


def srb_state():
    """The 18-dimensional single-rigid-body state of the MPC (Q1)

        x = [p (3),  vec R (9),  v (3),  w (3)]

    p, v: center of mass of the WHOLE robot (world frame); R: orientation of the torso,
    stored row by row (R.reshape(9)); w: angular velocity of the torso in the TORSO frame.
    """
    R = d.xmat[TORSO].reshape(3, 3)
    return np.r_[d.subtree_com[TORSO], R.reshape(9), com_jacobian() @ d.qvel, d.qvel[3:6]]


def _centroidal_inertia():
    I = np.zeros((3, 3)); c = d.subtree_com[TORSO]
    for b in range(1, m.nbody):
        R = d.ximat[b].reshape(3, 3); r = d.xipos[b] - c
        I += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return I


reset()
I_BODY = _centroidal_inertia()                # inertia of the whole robot about its COM, in the stance pose [kg m^2]
Q_NOM = d.qpos[7:].copy()                     # joint angles of the stance pose (18)
COM_HEIGHT_STANCE = float(d.subtree_com[TORSO][2])


def srb_jacobians(x, u, feet, dt):
    """Linearization of the discrete single-rigid-body model of Q1 at (x, u).

    Returns A = df/dx (18 x 18) and B = df/du (18 x 12), derived by hand for
        p+ = p + dt v,   v+ = v + dt (sum f / m - g z),
        w+ = w + dt I^-1 (R^T sum (p_i - p) x f_i - w x I w),
        R+ = R (I + W + W^2/2 + W^3/6),  W = dt [w]x.
    feet: (4, 3) world positions of the contact points. (The Q1 self test checks it
    against finite differences of YOUR srb_dynamics.)
    """
    p, R, w = x[0:3], x[3:12].reshape(3, 3), x[15:18]
    f = np.asarray(u, float).reshape(4, 3); F = f.sum(axis=0); r = np.asarray(feet, float) - p
    tau_w = np.cross(r, f).sum(axis=0)
    I_inv = np.linalg.inv(I_BODY)
    A = np.zeros((18, 18)); B = np.zeros((18, 12))
    A[0:3, 0:3] = np.eye(3); A[0:3, 12:15] = dt * np.eye(3)                        # p+
    A[12:15, 12:15] = np.eye(3)                                                    # v+
    A[15:18, 15:18] = np.eye(3) + dt * I_inv @ (skew(I_BODY @ w) - skew(w) @ I_BODY)   # w+
    A[15:18, 0:3] = dt * I_inv @ R.T @ skew(F)
    dRt = np.zeros((3, 9))                                                         # d(R^T tau)/d(vec R)
    for b in range(3):
        for a_ in range(3):
            dRt[a_, 3 * b + a_] = tau_w[b]
    A[15:18, 3:12] = dt * I_inv @ dRt
    for i in range(4):
        B[12:15, 3 * i:3 * i + 3] = dt / MASS * np.eye(3)
        B[15:18, 3 * i:3 * i + 3] = dt * I_inv @ R.T @ skew(r[i])
    W = skew(w) * dt; W2 = W @ W; T = np.eye(3) + W + W2 / 2 + W2 @ W / 6           # R+
    A[3:12, 3:12] = np.kron(np.eye(3), T.T)
    for k in range(3):
        dW = skew(np.eye(3)[k]) * dt
        dT = dW + (dW @ W + W @ dW) / 2 + (dW @ W2 + W @ dW @ W + W2 @ dW) / 6
        A[3:12, 15 + k] = (R @ dT).reshape(9)
    return A, B


def foot_pos(side):
    """Position of the sole center (3)."""
    return d.site_xpos[_FOOT_SITE[side]].copy()


def foot_axis(side):
    """Unit vector along the foot, heel -> toe (3)."""
    return d.site_xmat[_FOOT_SITE[side]].reshape(3, 3)[:, 0].copy()


def contact_points(side):
    """World positions of the heel and the toe of one foot: (p_heel, p_toe)."""
    p, ax = foot_pos(side), foot_axis(side)
    return p - HALF_FOOT * ax, p + HALF_FOOT * ax


def contact_jacobians(side):
    """3 x NV Jacobians of the heel and toe points: (J_heel, J_toe), with pdot = J qvel."""
    out = []
    for p in contact_points(side):
        J = np.zeros((3, NV)); mujoco.mj_jac(m, d, J, None, p, _FOOT_BODY[side])
        out.append(J)
    return out[0], out[1]


def _foot_task_jac(dd, side, yaw):
    Jp = np.zeros((3, NV)); Jr = np.zeros((3, NV))
    mujoco.mj_jacSite(m, dd, Jp, Jr, _FOOT_SITE[side])
    y_b = Rz(yaw)[:, 1]
    return np.vstack([Jp, y_b @ Jr, Jr[2]])


def foot_jacobian(side, yaw):
    """5 x NV task Jacobian of a swing foot.

    rows 0-2: velocity of the sole center (world x, y, z)
    row  3  : pitch rate of the foot (rotation about the body's lateral axis)
    row  4  : yaw rate of the foot (rotation about world z)
    """
    return _foot_task_jac(d, side, yaw)


def foot_jdot_qdot(side, yaw, eps=1e-6):
    """Jdot * qvel of the 5-D foot task (5), by a finite difference along the motion."""
    _ds.qpos[:] = d.qpos
    mujoco.mj_integratePos(m, _ds.qpos, d.qvel, eps)
    mujoco.mj_kinematics(m, _ds); mujoco.mj_comPos(m, _ds)
    return (_foot_task_jac(_ds, side, yaw) - _foot_task_jac(d, side, yaw)) @ d.qvel / eps


def foot_heading_error(side, yaw_des):
    """Orientation error of a swing foot (2): [pitch error, yaw error] in rad.

    Zero when the foot is flat and points along the desired heading."""
    e = np.cross(foot_axis(side), Rz(yaw_des)[:, 0])
    return np.array([Rz(yaw_des)[:, 1] @ e, e[2]])


# ---------------------------------------------------------------------------- #
# dynamics
# ---------------------------------------------------------------------------- #
def get_M():
    """Joint-space inertia matrix, NV x NV."""
    M = np.zeros((NV, NV))
    try:
        mujoco.mj_fullM(m, d, M)              # recent MuJoCo
    except TypeError:
        mujoco.mj_fullM(m, M, d.qM)           # older MuJoCo
    return M


def bias_force():
    """h (NV): Coriolis, centrifugal and gravity forces, plus the joint damping torques.

    Everything in  M qacc + h = tau + J_c^T f  that is not inertia, motor or contact."""
    return d.qfrc_bias - d.qfrc_passive


def arm_torque(kp=60.0, kd=3.0):
    """Hold the arms in their stance pose (8 torques, for the velocity indices ARMS)."""
    q = d.qpos[7:][ARMS - 6]
    return kp * (Q_NOM[ARMS - 6] - q) - kd * d.qvel[ARMS] + bias_force()[ARMS]


def ground_reaction():
    """What MuJoCo actually applied in the last step.

    Returns the total ground force on the robot (3) and a list of (point, force)."""
    F = np.zeros(3); pts = []; f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 != FLOOR and c.geom2 != FLOOR:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        f = c.frame.reshape(3, 3).T @ f6[:3]
        if c.geom2 == FLOOR:
            f = -f
        F += f; pts.append((c.pos.copy(), f))
    return F, pts


def apply_push(force):
    """External force [N] on the torso (world frame). Call with zeros to remove it."""
    d.xfrc_applied[TORSO, :3] = force


def apply_torques(tau):
    """Send 18 joint torques (velocity-index order 6..23) to the motors, clipped to their limits."""
    d.ctrl[:] = np.clip(tau, -TAU_LIM, TAU_LIM)


# ---------------------------------------------------------------------------- #
# QP solver
# ---------------------------------------------------------------------------- #
def solve_qp(H, g, C, lb, ub):
    """Solve   min_u  1/2 u^T H u + g^T u   subject to   lb <= C u <= ub.

    H must be symmetric positive definite. Use -np.inf / np.inf for one-sided
    constraints and lb = ub for equalities. Returns u, or raises if the solver fails.
    """
    prob = osqp.OSQP()
    prob.setup(sp.csc_matrix(np.triu(H)), np.asarray(g, float), sp.csc_matrix(C),
               np.asarray(lb, float), np.asarray(ub, float),
               verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000, polish=False)
    res = prob.solve()
    if res.x is None or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f'QP solver failed: {res.info.status}')
    return res.x


# ---------------------------------------------------------------------------- #
# gait clock
# ---------------------------------------------------------------------------- #
class Gait:
    """A periodic contact schedule for two legs.

    period : duration of one full cycle [s]
    duty   : fraction of the cycle each foot spends on the ground
    offset : phase offset of each leg (L, R). (0, 0.5) = the legs alternate.

    With duty > 0.5 both feet are on the ground for a while (double support).
    """

    def __init__(self, period=0.6, duty=0.65, offset=(0.0, 0.5)):
        self.period, self.duty, self.offset = period, duty, dict(zip(SIDES, offset))

    def phase(self, t, side):
        return (t / self.period + self.offset[side]) % 1.0

    def in_stance(self, t, side):
        """True if this foot should be on the ground at gait time t. Before t = 0: always True."""
        return True if t < 0 else self.phase(t, side) < self.duty

    def swing_progress(self, t, side):
        """0 at lift-off ... 1 at touch-down (only meaningful while the foot swings)."""
        return float(np.clip((self.phase(t, side) - self.duty) / (1.0 - self.duty), 0.0, 1.0))

    @property
    def t_stance(self):
        return self.period * self.duty

    @property
    def t_swing(self):
        return self.period * (1.0 - self.duty)


class Standing(Gait):
    """Both feet on the ground, always."""

    def in_stance(self, t, side):
        return True


# ---------------------------------------------------------------------------- #
# rendering
# ---------------------------------------------------------------------------- #
class DashViz:
    """Offscreen renderer that follows the robot. `viz.grab()` returns one RGB frame of `d`."""

    def __init__(self, width=640, height=480, azimuth=125.0, elevation=-12.0, distance=2.6):
        self.renderer = mujoco.Renderer(m, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance

    def grab(self):
        com = d.subtree_com[TORSO]
        self.cam.lookat[:] = [com[0], com[1], 0.5]            # follow the robot horizontally
        self.renderer.update_scene(d, camera=self.cam)
        return self.renderer.render().copy()


def show_video(frames, fps=33, path='_dash.mp4', width=600):
    """Write frames to mp4 (+ webm) and return an inline notebook video."""
    import base64
    import imageio
    from IPython.display import HTML
    frames = list(frames)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    webm = os.path.splitext(path)[0] + '.webm'
    imageio.mimsave(webm, frames, fps=fps, codec='libvpx-vp9', macro_block_size=1,
                    output_params=['-crf', '34', '-b:v', '0', '-deadline', 'realtime', '-cpu-used', '8'])

    def src(p, mime):
        with open(p, 'rb') as f:
            return f'<source src="data:{mime};base64,{base64.b64encode(f.read()).decode("ascii")}" type="{mime}">'

    return HTML(f'<video controls loop width="{width}">{src(path, "video/mp4")}{src(webm, "video/webm")}</video>')


def show_filmstrip(frames, n=6, title=''):
    """n evenly spaced frames in one row (works even where video embedding does not)."""
    import matplotlib.pyplot as plt
    frames = list(frames)
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    grid = np.concatenate([frames[i] for i in idx], axis=1)
    fig = plt.figure(figsize=(3.2 * len(idx), 2.6), dpi=130)
    plt.imshow(grid); plt.axis('off')
    if title:
        plt.title(title, fontsize=10)
    plt.tight_layout(); plt.show(); plt.close(fig)


def check(name, got, want, tol=1e-8):
    ok = np.allclose(np.asarray(got, float), np.asarray(want, float), atol=tol)
    print(f'{"PASS" if ok else "FAIL"}  {name}')
    if not ok:
        print('   yours   :', np.asarray(got)); print('   expected:', np.asarray(want))
    # (no return value, so that a check on the last line of a cell does not print "True")
