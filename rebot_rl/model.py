"""Build the simulation models from the copied cine MJCF (assets/source/).

Two variants, written to assets/:
- rebot_train.xml  fast: no contact physics. Collisions are checked (not simulated) every 5 ms cycle on
                   the full model's CAD convex pieces, with reBot_cine's planner pair rules; a contact
                   ends the episode. Used for training.
- rebot_full.xml   the original convex-hull mesh collisions, 0.5 ms physics. Used only by the sim2sim check.

Both replace the MuJoCo position servos of the source model with the real arm's MIT law, per joint:
    tau = clip(kp·(q* − q) + kd·(dq* − dq) + tau_ff, ±tau_max)
made of two actuators, a PD one (ctrl = q*) and a motor one (ctrl = kd·dq* + tau_ff), and the joint's
actuatorfrcrange clipping their sum like the motor does. A payload body sits at tool0 (the camera), mass set
at run time. Joint friction, damping and armature come from config/sysid.yaml.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "source" / "mjcf" / "rebotarm_dm_custom_cine.xml"
TRAIN_XML = ROOT / "assets" / "rebot_train.xml"
FULL_XML = ROOT / "assets" / "rebot_full.xml"


def load_cfg() -> dict:
    cfg = yaml.safe_load(open(ROOT / "config" / "robot.yaml"))
    sysid = ROOT / "config" / "sysid.yaml"
    cfg["sysid"] = yaml.safe_load(open(sysid)) if sysid.exists() else None
    return cfg


def _joint_dyn(cfg: dict) -> dict:
    """frictionloss, damping, armature per joint from sysid.yaml (defaults if not fitted yet)."""
    n = len(cfg["joint_names"])
    s = cfg.get("sysid") or {}
    return {
        "frictionloss": s.get("frictionloss", [0.3, 1.1, 0.9, 0.15, 0.1, 0.1]),
        "damping": s.get("damping", [0.1] * n),
        "armature": s.get("armature", [0.03, 0.03, 0.03, 0.004, 0.004, 0.004]),
    }


def build(full: bool, cfg: dict | None = None) -> str:
    cfg = cfg or load_cfg()
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    root.set("model", "rebot_full" if full else "rebot_train")
    root.find("compiler").set("meshdir", "source/meshes")
    opt = root.find("option")
    opt.set("timestep", str(0.0005 if full else cfg["physics_dt"]))

    if not full:
        # training: no contact physics at all; collisions are *checked* every cycle on the full model
        # (ArmSim.contact), and any contact ends the episode
        ET.SubElement(opt, "flag", contact="disable")
    # body pairs reBot_cine's planner does not check (shared/validation/collision.py, REBOT rules):
    # the shoulder sitting in the base, and the floor against the parts that are always above it
    contact = root.find("contact")
    for b1, b2 in (("base_link", "link2"), ("world", "base_link"), ("world", "link1"), ("world", "link2")):
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    # looks only: sky, checker floor (rendering)
    asset = root.find("asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.42 0.52 0.66",
                  rgb2="0.08 0.09 0.12", width="512", height="512")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.86 0.87 0.89",
                  rgb2="0.76 0.77 0.80", width="512", height="512", mark="edge", markrgb="0.6 0.6 0.65")
    ET.SubElement(asset, "material", name="floor", texture="grid", texrepeat="8 8", reflectance="0")
    for g in root.iter("geom"):
        if g.get("name") == "floor":
            g.set("material", "floor")
            g.attrib.pop("rgba", None)
    vis = root.find("visual")
    if vis is None:
        vis = ET.Element("visual")
        root.insert(2, vis)
    ET.SubElement(vis, "headlight", ambient="0.35 0.35 0.35", diffuse="0.5 0.5 0.5")
    ET.SubElement(vis, "quality", shadowsize="4096")

    dyn = _joint_dyn(cfg)
    names = cfg["joint_names"]
    for j in root.iter("joint"):
        if j.get("name") in names:
            i = names.index(j.get("name"))
            j.set("frictionloss", f"{dyn['frictionloss'][i]:.4f}")
            j.set("damping", f"{dyn['damping'][i]:.4f}")
            j.set("armature", f"{dyn['armature'][i]:.5f}")
            j.set("actuatorfrcrange", f"{-cfg['tau_max'][i]} {cfg['tau_max'][i]}")
            j.set("actuatorfrclimited", "true")

    # payload (camera) at tool0, a small box so its inertia scales with mass
    for body in root.iter("body"):
        site = body.find("site[@name='tool0']")
        if site is not None:
            pay = ET.SubElement(body, "body", name="payload", pos=site.get("pos"), quat=site.get("quat"))
            ET.SubElement(pay, "inertial", pos="0 0 0.03", mass="0.001", diaginertia="1e-7 1e-7 1e-7")
            break

    act = root.find("actuator")
    for a in list(act):
        act.remove(a)
    for i, n in enumerate(names):
        kp, kd = cfg["kp"][i], cfg["kd"][i]
        ET.SubElement(act, "general", name=f"pd_{n}", joint=n, gaintype="fixed", biastype="affine",
                      gainprm=f"{kp}", biasprm=f"0 {-kp} {-kd}", ctrllimited="false")
    for n in names:
        ET.SubElement(act, "motor", name=f"ff_{n}", joint=n, ctrllimited="false")

    # a site to push on for disturbance tests
    ET.indent(tree, space="  ")
    out = FULL_XML if full else TRAIN_XML
    tree.write(out, encoding="unicode")
    return str(out)


if __name__ == "__main__":
    import mujoco

    for full in (False, True):
        p = build(full)
        m = mujoco.MjModel.from_xml_path(p)
        print(p, "nq", m.nq, "nu", m.nu, "ngeom", m.ngeom, "dt", m.opt.timestep)
