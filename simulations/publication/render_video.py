"""
Renders a 3D video of the martian mission simulation with pybullet.

The script replays the trajectories saved by `martian_mission.py` (folder `states/`), it does not run the simulation again.
Each agent is a Husky rover driving over the map of the Thira region. Fading trails behind the rovers and the links of the
communication graph are drawn on the ground (hidden by the rovers thanks to the segmentation mask of the renderer), and a HUD
shows the time and the phase of the mission.

The video opens with the task decomposition (if `decomposition_result/decomposition_history.pkl` is available, it is saved by
`martian_mission.py`): seen from above, each task between agents that cannot communicate (dashed set) is split along the
communication path into subtasks whose sets are chained one after the other. The composition of the chain (filled set)
shrinks and slides over the iterations until it fits inside the original task.

Requirements (on top of the package requirements):
    pip install pybullet          # ffmpeg must be available on the PATH

Usage:
    python render_video.py                       # full video  -> martian_mission.mp4
    python render_video.py --preview 15          # single frame at t = 15 s -> preview.png
    python render_video.py --speed 2 --fps 30 --width 1920 --height 1080
    python render_video.py --preview-iteration 100   # single frame of the decomposition intro -> preview.png
    python render_video.py --no-intro                # only the mission
"""

import argparse
import glob
import os
import pickle
import subprocess
import tempfile

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

HERE   = os.path.dirname(os.path.realpath(__file__))
ASSETS = os.path.join(HERE, "..", "..", "assets")

# Same map extent used in the figures of martian_mission.py (km).
MAP_EXTENT  = (-25., 25., -7.5, 7.5)
# Communication graph of martian_mission.py.
COMM_EDGES  = [(1,2),(2,3),(3,4),(2,5),(1,6),(6,7),(7,8),(6,9),(9,10),(1,11),(11,12),(12,13),(14,10),(10,15)]
PHASES      = [(0., "Part 1 : Far from home"), (25., "Part 2 : The come back")]

TRAIL_SECONDS       = 6.     # length of the fading trail behind each rover
ROVER_SCALE         = 0.7    # husky is ~1 m long, the world unit is 1 km
ROVER_COLORED_LINKS = [0, 6] # base_link and top_plate_link of husky.urdf
LEADER              = 1

# Decomposition intro.
HISTORY_FILE        = os.path.join(HERE, "decomposition_result", "decomposition_history.pkl")
INTRO_SECONDS       = 9.     # iterations of the decomposition (log time scale : the early iterations are the ones with large changes)
INTRO_HOLD_SECONDS  = 2.     # final decomposition kept still
TRANSITION_SECONDS  = 2.     # camera move from the top view to the first view of the mission
INTRO_MAX_TASK_START = 25.   # only the tasks of part 1 are shown (the ones of part 2 are all centered on the leader and overlap)
INTRO_VIEW          = dict(target=[1.5, -1., 0.], distance=27., yaw=0., pitch=-89.)


def agent_colors(agent_ids):
    """Distinct colors (RGB 0-255). The leader agent is golden."""
    palette = [(230, 57, 70), (69, 123, 157), (42, 157, 143), (244, 162, 97), (131, 56, 236), (58, 134, 255),
               (255, 0, 110), (6, 214, 160), (17, 138, 178), (239, 71, 111), (255, 209, 102), (123, 44, 191),
               (0, 180, 216), (144, 190, 109), (249, 65, 68)]
    colors, k = {}, 0
    for agent in agent_ids:
        if agent == LEADER:
            colors[agent] = (255, 200, 40)
        else:
            colors[agent] = palette[k % len(palette)]
            k += 1
    return colors


def load_trajectories(states_folder):
    trajectories = {}
    for file in glob.glob(os.path.join(states_folder, "state_history_*.npy")):
        agent = int(os.path.basename(file).split("_")[-1].split(".")[0])
        trajectories[agent] = np.load(file)  # columns : time, x, y
    if not trajectories:
        raise FileNotFoundError(f"No trajectories found in {states_folder}. Run martian_mission.py with SAVE_SIMULATION = True first.")
    return dict(sorted(trajectories.items()))


def headings(trajectory, window=15):
    """Heading of the rover from its (smoothed) velocity. The last heading is kept when the rover is still."""
    velocity = np.gradient(trajectory[:, 1:], axis=0)
    kernel   = np.ones(window) / window
    velocity = np.stack([np.convolve(velocity[:, k], kernel, mode="same") for k in range(2)], axis=1)
    moving   = np.linalg.norm(velocity, axis=1) > 1e-4
    heading  = np.zeros(len(trajectory))
    last     = np.arctan2(*velocity[np.argmax(moving)][::-1]) if moving.any() else 0. # still rovers face their first motion
    for i, v in enumerate(velocity):
        if moving[i]:
            last = np.arctan2(v[1], v[0])
        heading[i] = last
    return heading


def map_texture():
    """Map of the region (slightly darkened so that the overlays pop out), saved as a texture file"""
    image = Image.open(os.path.join(ASSETS, "thira.png")).convert("RGB")
    image = image.resize((image.width * 4, image.height * 4), Image.LANCZOS) # the renderer samples the nearest texel
    image = Image.blend(image, Image.new("RGB", image.size, (20, 20, 20)), 0.25)
    file  = os.path.join(tempfile.mkdtemp(), "ground.png")
    image.save(file)
    return file


def create_ground():
    """Textured quad covering the map extent, over a large dusty plane so that the horizon is not empty"""
    x0, x1, y0, y1 = MAP_EXTENT
    visual = p.createVisualShape(p.GEOM_MESH, vertices=[[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]],
                                 indices=[0, 1, 2, 0, 2, 3], uvs=[[0, 0], [1, 0], [1, 1], [0, 1]], normals=[[0, 0, 1]] * 4)
    map_body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual)
    p.changeVisualShape(map_body, -1, textureUniqueId=p.loadTexture(map_texture()), rgbaColor=[1, 1, 1, 1])

    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[200, 200, 0.05], rgbaColor=[0.36, 0.22, 0.16, 1])
    dust_body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[0, 0, -0.08])
    return [map_body, dust_body]


class Camera:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.projection = p.computeProjectionMatrixFOV(fov=45, aspect=width / height, nearVal=0.1, farVal=200)
        self.view       = None

    def look_at(self, target, distance, yaw, pitch=-50):
        self.view = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=target, distance=distance, yaw=yaw, pitch=pitch, roll=0, upAxisIndex=2)

    def render(self):
        _, _, rgba, _, segmentation = p.getCameraImage(self.width, self.height, self.view, self.projection,
                                                       renderer=p.ER_TINY_RENDERER, lightDirection=[0.4, -0.6, 1.0], shadow=1)
        rgb          = np.reshape(rgba, (self.height, self.width, 4))[:, :, :3].astype(np.uint8)
        segmentation = np.reshape(segmentation, (self.height, self.width))
        return rgb, segmentation

    def project(self, points):
        """World points (n,2) on the ground -> pixel coordinates (n,2) and a mask of the points in front of the camera"""
        view       = np.reshape(self.view, (4, 4)).T # pybullet matrices are column major
        projection = np.reshape(self.projection, (4, 4)).T
        homogeneous = np.hstack([points, np.zeros((len(points), 1)), np.ones((len(points), 1))])
        clip  = homogeneous @ (projection @ view).T
        valid = clip[:, 3] > 1e-6
        ndc   = clip[:, :2] / np.where(valid, clip[:, 3], 1.)[:, None]
        pixels = np.stack([(ndc[:, 0] + 1) / 2 * self.width, (1 - ndc[:, 1]) / 2 * self.height], axis=1)
        return pixels, valid


def draw_ground_overlay(camera, trajectories, colors, index, trail_samples):
    """Communication links and fading trails as a transparent layer (to be shown only on the ground)"""
    overlay = Image.new("RGBA", (camera.width, camera.height), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay, "RGBA")
    scale   = camera.height / 720

    for i, j in COMM_EDGES:
        if i in trajectories and j in trajectories:
            (a, b), valid = camera.project(np.array([trajectories[i][index, 1:], trajectories[j][index, 1:]]))
            if valid.all():
                draw.line([tuple(a), tuple(b)], fill=(255, 255, 255, 120), width=max(1, int(2 * scale)))

    start = max(0, index - trail_samples)
    for agent, trajectory in trajectories.items():
        points, valid = camera.project(trajectory[start:index + 1:3, 1:])
        r, g, b = colors[agent]
        n = len(points)
        for k in range(1, n):
            if valid[k - 1] and valid[k]:
                fade = k / n
                draw.line([tuple(points[k - 1]), tuple(points[k])], fill=(r, g, b, int(230 * fade ** 1.5)), width=max(1, int(6 * scale * fade + 1)))
    return overlay


def load_decomposition_history(file):
    if not os.path.exists(file):
        return None
    with open(file, "rb") as f:
        history = pickle.load(f)
    history = [entry for entry in history if entry["time_interval"][0] < INTRO_MAX_TASK_START]
    for entry in history:
        hull = ConvexHull(entry["vertices"])
        entry["vertices"]  = entry["vertices"][hull.vertices]  # counter clockwise order, for drawing
        entry["equations"] = hull.equations                    # n@x + offset <= 0 inside the polytope (around the origin)
        # how much the composition of the subtasks exceeds the original task (zero when the decomposition is valid)
        composed  = entry["centers"].sum(axis=1)[:, None, :] + entry["scales"].sum(axis=1)[:, None, None] * entry["vertices"][None] - entry["center"]
        violation = composed @ entry["equations"][:, :2].T + entry["equations"][:, 2]
        entry["violation"] = np.maximum(violation.max(axis=(1, 2)), 0.)
    return history


def _dashed_polygon(draw, points, fill, width, dash):
    closed = np.vstack([points, points[:1]])
    for a, b in zip(closed[:-1], closed[1:]):
        length = np.linalg.norm(b - a)
        for start in np.arange(0, length, 2 * dash):
            end = min(start + dash, length)
            draw.line([tuple(a + (b - a) * start / length), tuple(a + (b - a) * end / length)], fill=fill, width=width)


def draw_decomposition_overlay(camera, history, iteration, anchors, colors, positions, opacity=1.):
    """Original tasks (dashed), chains of subtasks along the communication paths, and their composition (filled)"""
    overlay = Image.new("RGBA", (camera.width, camera.height), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay, "RGBA")
    scale   = camera.height / 720
    alpha   = lambda value: int(value * opacity)

    for i, j in COMM_EDGES:
        (a, b), valid = camera.project(np.array([positions[i], positions[j]]))
        if valid.all():
            draw.line([tuple(a), tuple(b)], fill=(255, 255, 255, alpha(90)), width=max(1, int(2 * scale)))

    for entry in history:
        anchor   = anchors[entry["parent_task_id"]]
        color    = colors[entry["target"]]
        centers  = entry["centers"][iteration]
        scales   = entry["scales"][iteration]
        vertices = entry["vertices"]

        target_set, _ = camera.project(anchor + entry["center"] + vertices)
        _dashed_polygon(draw, target_set, fill=(*color, alpha(255)), width=max(1, int(3 * scale)), dash=6 * scale)

        knots = anchor + np.vstack([np.zeros(2), np.cumsum(centers, axis=0)])
        for k in range(len(centers)): # each subtask : where the next agent of the path must be with respect to the previous one
            subtask_set, _ = camera.project(knots[k + 1] + scales[k] * vertices)
            node_color = colors[entry["path"][k + 1]]
            draw.polygon([tuple(q) for q in subtask_set], fill=(*node_color, alpha(40)), outline=(*node_color, alpha(150)))
        knot_pixels, _ = camera.project(knots)
        draw.line([tuple(q) for q in knot_pixels], fill=(255, 255, 255, alpha(200)), width=max(1, int(2 * scale)))
        for k, q in enumerate(knot_pixels):
            r = 3.5 * scale
            draw.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=(*colors[entry["path"][k]], alpha(255)), outline=(0, 0, 0, alpha(200)))

        composed_set, _ = camera.project(knots[-1] + scales.sum() * vertices)
        draw.polygon([tuple(q) for q in composed_set], fill=(*color, alpha(110)), outline=(255, 255, 255, alpha(230)), width=max(1, int(2 * scale)))
    return overlay


class Hud:
    def __init__(self, width, height, colors):
        self.width, self.height, self.colors = width, height, colors
        size = max(14, height // 40)
        try:
            self.font       = ImageFont.truetype("DejaVuSans.ttf", size)
            self.font_big   = ImageFont.truetype("DejaVuSans-Bold.ttf", int(size * 1.5))
            self.font_small = ImageFont.truetype("DejaVuSans.ttf", int(size * 0.8))
        except OSError:
            self.font = self.font_big = self.font_small = ImageFont.load_default()

    def _panel(self, draw, title, subtitle, info):
        pad = self.height // 40
        width = max(draw.textlength(title, font=self.font_big), draw.textlength(info, font=self.font)) + 3 * pad
        draw.rounded_rectangle([pad, pad, pad + width, pad + self.height * 0.16], radius=12, fill=(0, 0, 0, 150))
        draw.text((2 * pad, 1.6 * pad), title, font=self.font_big, fill=(255, 255, 255))
        draw.text((2 * pad, 1.6 * pad + self.height * 0.055), subtitle, font=self.font, fill=(255, 200, 40))
        draw.text((2 * pad, 1.6 * pad + self.height * 0.095), info, font=self.font, fill=(230, 230, 230))

    def draw_intro(self, frame, history, iteration, n_iterations, opacity=1.):
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay, "RGBA")
        pad     = self.height // 40
        self._panel(draw, "Martian mission - decentralized STL control", "Part 0 : Distributed task decomposition",
                    f"iteration {iteration + 1:4d} / {n_iterations}")

        # explanation and legend (bottom left)
        lines = ["Tasks between agents that cannot communicate are split",
                 "into subtasks along the communication path.",
                 "- - -  original task         ■  composition of the subtasks",
                 "○  subtask on each link of the path",
                 "sets drawn from the leader position at the start of each task"]
        row = self.font_small.size * 1.4
        box_w = max(draw.textlength(line, font=self.font_small) for line in lines) + 2 * pad
        y0 = self.height - 2.5 * pad - len(lines) * row - pad
        draw.rounded_rectangle([pad, y0, pad + box_w, y0 + len(lines) * row + pad], radius=12, fill=(0, 0, 0, 150))
        for k, line in enumerate(lines):
            draw.text((2 * pad, y0 + pad / 2 + k * row), line, font=self.font_small, fill=(255, 255, 255))

        # largest inclusion violation among the composed sets (bottom right), over the iterations (log scale)
        w, h = self.width * 0.2, self.height * 0.1
        x0, y1 = self.width - 1.5 * pad - w, self.height - 2.5 * pad
        draw.rounded_rectangle([x0 - pad, y1 - h - 2.4 * pad, x0 + w + pad / 2, y1 + 1.6 * pad], radius=12, fill=(0, 0, 0, 150))
        draw.text((x0, y1 - h - 2. * pad), "max inclusion violation [km]", font=self.font_small, fill=(255, 255, 255))
        violation = np.max([entry["violation"] for entry in history], axis=0)
        top  = violation.max()
        to_y = lambda v: y1 - h * v / top
        to_x = lambda k: x0 + w * np.log1p(k) / np.log1p(n_iterations - 1)
        ks   = np.unique(np.round(np.expm1(np.linspace(0, np.log1p(iteration), 200))).astype(int))
        curve = [(to_x(k), to_y(violation[k])) for k in ks]
        if len(curve) > 1:
            draw.polygon(curve + [(curve[-1][0], y1), (curve[0][0], y1)], fill=(255, 200, 40, 70))
            draw.line(curve, fill=(255, 200, 40, 255), width=2)
        draw.line([x0, y1, x0 + w, y1], fill=(255, 255, 255, 120), width=1)
        draw.text((x0, y1 + 0.3 * pad), "1", font=self.font_small, fill=(200, 200, 200))
        draw.text((x0 + w - draw.textlength(str(n_iterations), font=self.font_small), y1 + 0.3 * pad), str(n_iterations), font=self.font_small, fill=(200, 200, 200))
        draw.text((x0 + w / 2 - draw.textlength("iteration", font=self.font_small) / 2, y1 + 0.3 * pad), "iteration", font=self.font_small, fill=(200, 200, 200))

        if opacity < 1.:
            data = np.asarray(overlay).copy()
            data[:, :, 3] = (data[:, :, 3] * opacity).astype(np.uint8)
            overlay = Image.fromarray(data)
        return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

    def draw(self, frame, time, final_time):
        draw  = ImageDraw.Draw(frame, "RGBA")
        pad   = self.height // 40
        phase = [name for start, name in PHASES if time >= start][-1]

        # top-left panel : title, phase and time
        title = "Martian mission - decentralized STL control"
        draw.rounded_rectangle([pad, pad, 3 * pad + draw.textlength(title, font=self.font_big), pad + self.height * 0.16], radius=12, fill=(0, 0, 0, 150))
        draw.text((2 * pad, 1.6 * pad), title, font=self.font_big, fill=(255, 255, 255))
        draw.text((2 * pad, 1.6 * pad + self.height * 0.055), phase, font=self.font, fill=(255, 200, 40))
        draw.text((2 * pad, 1.6 * pad + self.height * 0.095), f"t = {time:5.1f} s", font=self.font, fill=(230, 230, 230))

        # time bar
        bar_y = self.height - 2 * pad
        draw.rectangle([pad, bar_y, self.width - pad, bar_y + pad // 2], fill=(255, 255, 255, 60))
        draw.rectangle([pad, bar_y, pad + (self.width - 2 * pad) * time / final_time, bar_y + pad // 2], fill=(255, 200, 40, 220))

        # legend
        row = self.height * 0.028
        x, y = self.width - pad - self.width * 0.12, pad
        draw.rounded_rectangle([x - pad, y, self.width - pad, y + (len(self.colors) + 1) * row + pad], radius=12, fill=(0, 0, 0, 150))
        y += pad // 2
        dot = self.font_small.size
        for agent, color in self.colors.items():
            draw.ellipse([x, y + 0.15 * dot, x + 0.8 * dot, y + 0.95 * dot], fill=color)
            draw.text((x + 1.3 * dot, y), f"Agent {agent}" + ("  (leader)" if agent == LEADER else ""), font=self.font_small, fill=(255, 255, 255))
            y += row
        draw.line([x, y + 0.55 * dot, x + 0.8 * dot, y + 0.55 * dot], fill=(255, 255, 255, 180), width=2)
        draw.text((x + 1.3 * dot, y), "comm. link", font=self.font_small, fill=(255, 255, 255))
        return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", default=os.path.join(HERE, "states"), help="folder with the saved state histories")
    parser.add_argument("--out", default=os.path.join(HERE, "martian_mission.mp4"))
    parser.add_argument("--speed", type=float, default=2.0, help="simulated seconds per video second")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--preview", type=float, default=None, help="render a single frame at this time (s) to preview.png")
    parser.add_argument("--preview-iteration", type=int, default=None, help="render a single frame of the decomposition intro to preview.png")
    parser.add_argument("--history", default=HISTORY_FILE, help="decomposition history saved by martian_mission.py")
    parser.add_argument("--no-intro", action="store_true", help="skip the decomposition intro")
    args = parser.parse_args()

    trajectories = load_trajectories(args.states)
    colors       = agent_colors(list(trajectories))
    times        = next(iter(trajectories.values()))[:, 0]
    dt           = times[1] - times[0]
    final_time   = times[-1]
    heading      = {agent: headings(trajectory) for agent, trajectory in trajectories.items()}
    trail_samples = int(TRAIL_SECONDS / dt)

    # ---------------- scene ----------------
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    ground_bodies = create_ground()
    rovers = {}
    for agent, trajectory in trajectories.items():
        rover = p.loadURDF("husky/husky.urdf", [*trajectory[0, 1:], 0.], globalScaling=ROVER_SCALE)
        for link in ROVER_COLORED_LINKS: # chassis and top plate in the agent color (wheels keep their dark color)
            p.changeVisualShape(rover, link, rgbaColor=[c / 255 for c in colors[agent]] + [1])
        rovers[agent] = rover

    camera = Camera(args.width, args.height)
    hud    = Hud(args.width, args.height, colors)

    def index_at(time):
        return min(int(round(time / dt)), len(times) - 1)

    def framing(time):
        """Center of the swarm and camera distance that keeps it in view"""
        positions = np.array([trajectory[index_at(time), 1:] for trajectory in trajectories.values()])
        center    = positions.mean(axis=0)
        spread    = np.max(np.linalg.norm(positions - center, axis=1))
        return np.array([center[0], center[1], np.clip(1.6 * spread, 14., 34.)])

    def render(time, framing_values):
        index = index_at(time)
        for agent, rover in rovers.items():
            p.resetBasePositionAndOrientation(rover, [*trajectories[agent][index, 1:], 0.], p.getQuaternionFromEuler([0, 0, heading[agent][index]]))

        x, y, distance = framing_values
        camera.look_at([x, y, 0.], distance, yaw=20 * np.sin(2 * np.pi * time / final_time)) # slowly orbiting camera
        rgb, segmentation = camera.render()

        # trails and links only where the ground is visible (rovers hide them)
        overlay = draw_ground_overlay(camera, trajectories, colors, index, trail_samples)
        on_ground = np.isin(segmentation, ground_bodies)
        overlay_array = np.asarray(overlay).copy()
        overlay_array[~on_ground, 3] = 0
        frame = Image.alpha_composite(Image.fromarray(rgb).convert("RGBA"), Image.fromarray(overlay_array)).convert("RGB")
        return hud.draw(frame, time, final_time)

    # ---------------- decomposition intro ----------------
    history   = None if args.no_intro else load_decomposition_history(args.history)
    if history is None and not args.no_intro:
        print(f"No decomposition history found at {args.history} (run martian_mission.py to create it) : the intro is skipped.")
    if history:
        n_iterations = len(history[0]["scales"])
        positions    = {agent: trajectory[0, 1:] for agent, trajectory in trajectories.items()}
        # each task is shown around the position of its source agent at the start of the task (where the formation will be needed)
        anchors      = {entry["parent_task_id"]: trajectories[entry["source"]][index_at(entry["time_interval"][0]), 1:] for entry in history}

        def render_intro(iteration, view=None, opacity=1.):
            """Frame of the intro. With view = None the top view is used (its image is computed once)"""
            if view is None:
                if not hasattr(render_intro, "top_view"):
                    render(0., framing(0.)) # rovers in their initial pose
                    camera.look_at(**INTRO_VIEW)
                    render_intro.top_view = (camera.view, *camera.render())
                camera.view, rgb, segmentation = render_intro.top_view
            else:
                camera.look_at(**view)
                rgb, segmentation = camera.render()
            overlay = np.asarray(draw_decomposition_overlay(camera, history, iteration, anchors, colors, positions, opacity)).copy()
            overlay[~np.isin(segmentation, ground_bodies), 3] = 0
            frame = Image.alpha_composite(Image.fromarray(rgb).convert("RGBA"), Image.fromarray(overlay)).convert("RGB")
            return hud.draw_intro(frame, history, iteration, n_iterations, opacity)

        def intro_frames():
            n_run  = int(INTRO_SECONDS * args.fps)
            # log time scale over the iterations
            for k in range(n_run):
                yield render_intro(int(round(np.expm1(np.log1p(n_iterations - 1) * k / (n_run - 1)))))
            for _ in range(int(INTRO_HOLD_SECONDS * args.fps)):
                yield render_intro(n_iterations - 1)
            # camera move toward the first view of the mission while the sets fade out
            x, y, distance = framing(0.)
            start, end = INTRO_VIEW, dict(target=[x, y, 0.], distance=distance, yaw=0., pitch=-50.)
            n_move = int(TRANSITION_SECONDS * args.fps)
            for k in range(n_move):
                u = k / (n_move - 1)
                u = u * u * (3 - 2 * u) # smoothstep
                view = {key: (1 - u) * np.asarray(start[key]) + u * np.asarray(end[key]) for key in start}
                view["target"] = list(view["target"])
                view = {key: (value if key == "target" else float(value)) for key, value in view.items()}
                yield render_intro(n_iterations - 1, view, opacity=1 - u)

        if args.preview_iteration is not None:
            render_intro(min(args.preview_iteration, n_iterations - 1)).save(os.path.join(HERE, "preview.png"))
            print("saved", os.path.join(HERE, "preview.png"))
            return

    if args.preview is not None:
        render(args.preview, framing(args.preview)).save(os.path.join(HERE, "preview.png"))
        print("saved", os.path.join(HERE, "preview.png"))
        return

    # ---------------- video ----------------
    n_frames = int(final_time / args.speed * args.fps) + 1
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", args.out],
                              stdin=subprocess.PIPE)
    if history:
        for k, frame in enumerate(intro_frames()):
            ffmpeg.stdin.write(frame.tobytes())
            if k % args.fps == 0:
                print(f"\rintro frame {k + 1}", end="", flush=True)
        print()
    smooth = framing(0.)
    for k in range(n_frames):
        time   = min(k * args.speed / args.fps, final_time)
        smooth = 0.96 * smooth + 0.04 * framing(time) # smooth camera motion
        ffmpeg.stdin.write(render(time, smooth).tobytes())
        if k % args.fps == 0:
            print(f"\rframe {k + 1}/{n_frames}", end="", flush=True)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    p.disconnect()
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
