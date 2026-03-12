import os
import math
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

BASE_POSE = {
    "head": (0.0, 8.3),
    "chin": (0.0, 7.85),
    "neck": (0.0, 7.2),
    "shoulder_l": (-1.3, 7.1),
    "shoulder_r": (1.3, 7.1),
    "elbow_l": (-2.2, 5.9),
    "elbow_r": (2.2, 5.9),
    "wrist_l": (-2.8, 4.4),
    "wrist_r": (2.8, 4.4),
    "hip_l": (-0.9, 4.1),
    "hip_r": (0.9, 4.1),
    "spine_mid": (0.0, 5.7),
}

BONES = [
    ("head", "chin"), ("chin", "neck"), ("neck", "shoulder_l"), ("neck", "shoulder_r"),
    ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r"),
    ("shoulder_l", "hip_l"), ("shoulder_r", "hip_r"), ("hip_l", "hip_r"), ("neck", "spine_mid")
]

def _hand_points(wx, wy, side="r", open_scale=1.0):
    d = 1 if side == "r" else -1
    palm = (wx + 0.28 * d, wy + 0.10)
    fingers = []
    for bo, ln in zip([0.18, 0.08, -0.02, -0.12, -0.22], [0.55, 0.68, 0.74, 0.66, 0.52]):
        p0 = (palm[0] + 0.10 * d, palm[1] + bo * 0.35)
        p1 = (p0[0] + 0.22 * d * open_scale, p0[1] + 0.10)
        p2 = (p1[0] + ln * 0.45 * d * open_scale, p1[1] + 0.08)
        p3 = (p2[0] + ln * 0.35 * d * open_scale, p2[1] + 0.05)
        fingers.append([p0, p1, p2, p3])
    thumb = [(palm[0], palm[1] - 0.08), (palm[0] + 0.18 * d, palm[1] - 0.22), (palm[0] + 0.33 * d, palm[1] - 0.28)]
    return palm, fingers, thumb

def _pose_for_gloss(gloss, phase, intensity="normal"):
    p = dict(BASE_POSE)
    sway = 0.08 * math.sin(phase * 2 * math.pi)
    p["head"] = (p["head"][0] + sway, p["head"][1])
    p["chin"] = (p["chin"][0] + sway, p["chin"][1])
    p["neck"] = (p["neck"][0] + 0.5 * sway, p["neck"][1])

    if gloss == "PROGRESS":
        dx = 1.7 * phase
        p["wrist_r"] = (2.4 + dx, 4.8 + 0.15 * phase)
        p["elbow_r"] = (1.9 + dx * 0.45, 5.8)
    elif gloss == "I":
        p["wrist_r"] = (0.5, 5.9)
        p["elbow_r"] = (1.45, 6.15)
    elif gloss == "HAPPY":
        lift = 0.10 * math.sin(phase * math.pi)
        p["wrist_l"] = (-0.9, 5.55 + lift)
        p["wrist_r"] = (0.9, 5.55 + lift)
        p["elbow_l"] = (-1.5, 6.0)
        p["elbow_r"] = (1.5, 6.0)
    elif gloss == "VERY":
        amp = 0.28 if intensity == "high" else 0.16
        bounce = amp * math.sin(phase * 6 * math.pi)
        p["wrist_l"] = (-0.9, 5.55 + bounce)
        p["wrist_r"] = (0.9, 5.55 + bounce)
        p["elbow_l"] = (-1.5, 6.0 + bounce * 0.4)
        p["elbow_r"] = (1.5, 6.0 + bounce * 0.4)
    elif gloss == "THANK-YOU":
        p["wrist_r"] = (0.4 + 1.2 * phase, 6.0 - 0.4 * phase)
        p["elbow_r"] = (1.2, 6.1)
    elif gloss == "WORK":
        bounce = 0.18 * math.sin(phase * 4 * math.pi)
        p["wrist_l"] = (-0.65, 5.25 + bounce)
        p["wrist_r"] = (0.65, 5.25 - bounce)
        p["elbow_l"] = (-1.35, 5.95)
        p["elbow_r"] = (1.35, 5.95)
    return p

def _render_face(ax, emotion="neutral"):
    circ = plt.Circle((0, 8.2), 0.6, fill=False, linewidth=1.6)
    ax.add_patch(circ)
    brow_y = 8.45 if emotion == "happy" else 8.38
    ax.plot([-0.22, -0.06], [brow_y, brow_y + 0.04], linewidth=1.2)
    ax.plot([0.06, 0.22], [brow_y + 0.04, brow_y], linewidth=1.2)
    ax.plot([-0.16, -0.16], [8.22, 8.22], marker="o", markersize=2)
    ax.plot([0.16, 0.16], [8.22, 8.22], marker="o", markersize=2)
    xs = np.linspace(-0.18, 0.18, 40)
    ys = 7.96 + (0.06 * np.sin((xs / 0.18) * np.pi) if emotion == "happy" else 0 * xs)
    ax.plot(xs, ys, linewidth=1.2)

def _draw_skeleton(ax, pose):
    for a, b in BONES:
        ax.plot([pose[a][0], pose[b][0]], [pose[a][1], pose[b][1]], linewidth=2.2)
    ax.scatter([v[0] for v in pose.values()], [v[1] for v in pose.values()], s=12)

def _draw_hands(ax, pose, gloss):
    open_scale = 1.1 if gloss in {"HAPPY", "VERY"} else 0.9
    for side, wrist_key in [("l", "wrist_l"), ("r", "wrist_r")]:
        wx, wy = pose[wrist_key]
        palm, fingers, thumb = _hand_points(wx, wy, side=side, open_scale=open_scale)
        ax.plot([wx, palm[0]], [wy, palm[1]], linewidth=1.4)
        for finger in fingers:
            xs = [p[0] for p in finger]
            ys = [p[1] for p in finger]
            ax.plot(xs, ys, linewidth=1.0)
            ax.scatter(xs, ys, s=6)
        tx = [p[0] for p in thumb]
        ty = [p[1] for p in thumb]
        ax.plot(tx, ty, linewidth=1.0)
        ax.scatter(tx, ty, s=6)

def render_sign_animation(plan, out_gif="outputs/demo.gif", fps=12, frames_per_sign=24):
    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    glosses = [str(g).upper() for g in plan["gloss"]]
    emotion = plan.get("emotion", "neutral")
    intensity = plan.get("intensity", "normal")
    frames = []
    for gloss in glosses:
        for i in range(frames_per_sign):
            phase = i / max(frames_per_sign - 1, 1)
            pose = _pose_for_gloss(gloss, phase, intensity=intensity)
            fig = plt.figure(figsize=(5, 7))
            ax = plt.gca()
            ax.set_facecolor("black")
            fig.patch.set_facecolor("black")
            _draw_skeleton(ax, pose)
            _draw_hands(ax, pose, gloss)
            _render_face(ax, emotion=emotion)
            ax.set_xlim(-4.5, 4.5)
            ax.set_ylim(3.2, 9.2)
            ax.axis("off")
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba()))
            plt.close(fig)
    imageio.mimsave(out_gif, frames, fps=fps)
    return out_gif
