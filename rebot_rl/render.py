"""Offscreen video rendering of logged runs (full-detail model, CAD meshes), panels side by side."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import FULL_XML

FONT_PATHS = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
              "/System/Library/Fonts/Helvetica.ttc"]


def _font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Panel:
    def __init__(self, w=640, h=540, lookat=(0.18, 0.0, 0.22), distance=1.05, azimuth=140, elevation=-22):
        self.m = mujoco.MjModel.from_xml_path(str(FULL_XML))
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, w)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, h)
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.opt = mujoco.MjvOption()

    def _sphere(self, pos, rgba, size=0.008):
        sc = self.r.scene
        if sc.ngeom >= sc.maxgeom:
            return
        mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                            np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
        sc.ngeom += 1

    def frame(self, q, markers=(), trail=(), trail_rgba=(0.1, 0.7, 0.3, 0.5), push=None):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam, self.opt)
        for p in trail:
            self._sphere(p, trail_rgba, 0.0025)
        for pos, rgba, size in markers:
            self._sphere(pos, rgba, size)
        if push is not None and np.linalg.norm(push[1]) > 0:
            sc = self.r.scene
            if sc.ngeom < sc.maxgeom:
                a = np.asarray(push[0], float)
                b = a + np.asarray(push[1], float) * 0.008
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                                    np.zeros(9), np.array([1, 0.2, 0.1, 1], np.float32))
                mujoco.mjv_connector(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.006, b, a)
                sc.ngeom += 1
        return self.r.render().copy()


def label(img: np.ndarray, lines: list[str], title: str | None = None, color=(255, 255, 255)) -> np.ndarray:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    y = 10
    if title:
        f = _font(26)
        dr.rectangle([0, 0, im.width, 44], fill=(20, 20, 24))
        dr.text((14, 8), title, font=f, fill=color)
        y = 52
    f = _font(19)
    if lines:
        w = max(dr.textlength(ln, font=f) for ln in lines)
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).rounded_rectangle([8, y - 4, 22 + w, y + 25 * len(lines) + 2], 6, fill=(255, 255, 255, 200))
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        dr = ImageDraw.Draw(im)
    for ln in lines:
        dr.text((15, y), ln, font=f, fill=(20, 20, 25))
        y += 25
    return np.asarray(im)


def caption(img: np.ndarray, text: str, h=48) -> np.ndarray:
    bar = Image.new("RGB", (img.shape[1], h), (20, 20, 24))
    ImageDraw.Draw(bar).text((16, 10), text, font=_font(22), fill=(235, 235, 235))
    return np.vstack([np.asarray(bar), img])


def write(path: str | Path, frames: list[np.ndarray], fps=30):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    return path
