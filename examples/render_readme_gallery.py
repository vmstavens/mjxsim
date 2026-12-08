"""Render the README gallery from package code and a DDPM illustration.

Run from the repository root with an offscreen MuJoCo backend, for example:

    MUJOCO_GL=egl SDL_VIDEODRIVER=dummy uv run --no-sync python examples/render_readme_gallery.py

The cable and PushT frames are real simulations driven by scripted motion; they
are not recordings of trained policies. The third animation visualizes the
Diffusers DDPM forward noising equation and does not show a learned sampler.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import mujoco as mj
import numpy as np
import torch
from diffusers import DDPMScheduler
from PIL import Image, ImageDraw, ImageFont

import mjxsim
from mjxsim.envs.pushert import PushTEnv

WIDTH, HEIGHT = 600, 360
FRAMES = 72
BACKGROUND = "#17181c"
ACCENT = "#ff874c"
MUTED = "#b4aea9"
WHITE = "#f4f3f2"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def rounded_label(draw: ImageDraw.ImageDraw, text: str, x: int, y: int) -> None:
    face = font(12, True)
    bounds = draw.textbbox((0, 0), text, font=face)
    width = bounds[2] + 22
    draw.rounded_rectangle((x, y, x + width, y + 26), radius=13, fill="#473027")
    draw.text((x + 11, y + 5), text, font=face, fill=ACCENT)


def save_animation(frames: list[Image.Image], path: Path, duration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"{path}: {len(frames)} frames, {path.stat().st_size / 1024:.0f} KiB")


def cable_frames() -> list[Image.Image]:
    """Simulate a segmented cable attached to a moving mocap anchor."""
    scene = mj.MjSpec()
    scene.option.timestep = 0.002
    scene.visual.headlight.ambient = [0.55, 0.55, 0.55]
    scene.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    scene.worldbody.add_light(
        pos=[0, -0.8, 2], dir=[0, 0.3, -1], diffuse=[0.9, 0.95, 1]
    )
    scene.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[20, 20, 0.1],
        rgba=[0.065, 0.065, 0.07, 1],
    )
    scene.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.004],
        size=[0.43, 0.004],
        rgba=[0.14, 0.14, 0.15, 1],
        contype=0,
        conaffinity=0,
    )
    anchor = scene.worldbody.add_body(name="anchor", mocap=True, pos=[0, -0.18, 0.52])
    anchor.add_geom(
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.025, 0, 0],
        rgba=[0.85, 0.94, 0.9, 1],
        contype=0,
        conaffinity=0,
    )
    cable = mjxsim.cable(
        count=16,
        size=0.52,
        segment_size=0.012,
        mass=0.008,
        bend=450_000,
        twist=60_000,
        initial="fixed",
        rgba=[1.0, 0.4, 0.16, 1],
    )
    cable.add_material(
        name="sheath", rgba=[1.0, 0.34, 0.12, 1], emission=0.22, specular=0.25
    )
    for geom in cable.geoms:
        geom.material = "sheath"
    anchor.add_frame().attach_body(cable.worldbody.first_body())
    model = scene.compile()
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0, 0.05, 0.22]
    camera.distance = 1.05
    camera.azimuth = 120
    camera.elevation = -38
    renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
    result = []
    try:
        # Let the cable settle into periodic motion before recording one cycle.
        steps_per_frame = 33
        cycle_steps = FRAMES * steps_per_frame
        warmup_steps = 2 * cycle_steps
        for step in range(warmup_steps + cycle_steps):
            phase = 2 * math.pi * step / cycle_steps
            data.mocap_pos[0] = [
                0.12 * math.sin(phase),
                -0.18 + 0.05 * math.cos(2 * phase),
                0.52,
            ]
            mj.mj_step(model, data)
            if step >= warmup_steps and step % steps_per_frame == 0:
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render()).convert("RGB")
                draw = ImageDraw.Draw(frame)
                rounded_label(draw, "MUJOCO", 20, 18)
                draw.text((20, 323), "SEGMENTED CABLE", font=font(14, True), fill=WHITE)
                draw.text((412, 325), "scripted anchor", font=font(12), fill=MUTED)
                result.append(frame)
    finally:
        renderer.close()
    return result


def recolor_pusht(frame: np.ndarray) -> Image.Image:
    """Recolor the environment rendering while retaining the actual shapes."""
    colors = {
        (255, 255, 255): (24, 25, 29),  # canvas
        (211, 211, 211): (76, 76, 79),  # walls
        (144, 238, 144): (111, 73, 56),  # goal
        (143, 163, 184): (238, 237, 234),  # block
        (119, 136, 153): (185, 184, 181),  # block outline
        (78, 126, 255): (255, 135, 76),  # pusher
        (65, 105, 225): (201, 88, 42),  # pusher outline
    }
    image = frame.copy()
    for original, replacement in colors.items():
        image[np.all(frame == original, axis=-1)] = replacement
    return Image.fromarray(image)


def pusht_frames() -> list[Image.Image]:
    """Record PushT with a slow, scripted pusher trajectory."""
    env = PushTEnv(
        render_mode="rgb_array",
        observation_width=512,
        observation_height=512,
        damping=0.7,
    )
    # The T starts 60 units from the goal, already oriented toward it.  The
    # reset coordinates account for PushT's legacy center-of-gravity offset.
    start = np.array([114.5786437626905, 397.4213562373095])
    direction = np.array([2**-0.5, -(2**-0.5)])
    env.reset(
        seed=4,
        options={
            "reset_to_state": [*start, 181.75378797541254, 285.2462120245875, np.pi / 4]
        },
    )
    frames = []
    success = False
    try:
        for index in range(FRAMES):
            action = start + direction * (1.8 * (index + 1))
            _, _, terminated, _, info = env.step(action)
            # _render() captures the environment without the action-target cross.
            rendered = recolor_pusht(env._render())
            rendered = rendered.resize((322, 322), Image.Resampling.LANCZOS)
            frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
            frame.paste(rendered, (18, 19))
            draw = ImageDraw.Draw(frame)
            rounded_label(draw, "PUSH T", 365, 32)
            draw.text((365, 90), "Learn from", font=font(24, True), fill=WHITE)
            draw.text((365, 121), "demonstrations", font=font(24, True), fill=WHITE)
            draw.text((365, 179), "SCRIPTED PUSHER", font=font(11, True), fill=MUTED)
            draw.text((365, 214), "GOAL COVERAGE", font=font(11, True), fill=MUTED)
            coverage = float(info["coverage"])
            draw.rounded_rectangle((365, 244, 560, 250), radius=3, fill="#48474a")
            if coverage > 0:
                draw.rounded_rectangle(
                    (365, 244, 365 + int(195 * coverage), 250), radius=3, fill=ACCENT
                )
            draw.text((365, 267), f"{coverage:.0%}", font=font(18, True), fill=ACCENT)
            if terminated and info["is_success"]:
                draw.text((365, 302), "SUCCESS", font=font(15, True), fill=WHITE)
                frames.append(frame)
                # Hold the verified final state long enough to see the alignment.
                frames.extend([frame.copy() for _ in range(20)])
                print(f"PushT success: {coverage:.1%} goal coverage")
                success = True
                break
            frames.append(frame)
    finally:
        env.close()
    if not success:
        raise RuntimeError("Scripted PushT rollout did not reach the success threshold")
    return frames


def diffusion_frames() -> list[Image.Image]:
    """Illustrate the DDPM forward noise equation on an action sequence."""
    scheduler = DDPMScheduler(
        num_train_timesteps=100, beta_schedule="squaredcos_cap_v2"
    )
    x = np.linspace(0, 1, 32)
    clean = 0.52 * np.sin(2 * np.pi * x - 0.6) + 0.18 * np.sin(4 * np.pi * x)
    generator = np.random.default_rng(42)
    noise = generator.normal(0, 0.7, size=x.shape)
    clean_tensor = torch.tensor(clean[None, :], dtype=torch.float32)
    noise_tensor = torch.tensor(noise[None, :], dtype=torch.float32)
    left, top, right, bottom = 38, 101, 562, 266

    def points(values: np.ndarray) -> list[tuple[int, int]]:
        xs = left + x * (right - left)
        ys = (top + bottom) / 2 - np.clip(values, -1.8, 1.8) * 42
        return list(zip(xs.astype(int), ys.astype(int)))

    frames = []
    for index in range(FRAMES):
        # Sweep up and back down the forward schedule; this is not a trained sampler.
        level = (1 - math.cos(2 * math.pi * index / (FRAMES - 1))) / 2
        timestep = min(99, round(level * 99))
        noisy = scheduler.add_noise(
            clean_tensor, noise_tensor, torch.tensor([timestep], dtype=torch.long)
        )[0].numpy()
        frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(frame)
        rounded_label(draw, "DIFFUSION", 20, 18)
        draw.text((350, 24), "FORWARD NOISING", font=font(11, True), fill=MUTED)
        draw.text((38, 65), "Action sequence", font=font(16, True), fill=WHITE)
        for row in range(5):
            y = top + row * (bottom - top) // 4
            draw.line((left, y, right, y), fill="#3d3d40", width=1)
        for column in range(9):
            px = left + column * (right - left) // 8
            draw.line((px, top, px, bottom), fill="#333337", width=1)
        draw.line(points(clean), fill="#77706d", width=2)
        draw.line(points(noisy), fill=ACCENT, width=3, joint="curve")
        for px, py in points(noisy):
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=ACCENT)
        draw.text((38, 289), "STEP", font=font(11, True), fill=MUTED)
        draw.rounded_rectangle((145, 293, 442, 299), radius=3, fill="#48474a")
        if level > 0:
            draw.rounded_rectangle(
                (145, 293, 145 + int(level * 297), 299), radius=3, fill=ACCENT
            )
        draw.text((468, 284), f"t = {timestep:02}", font=font(15, True), fill=WHITE)
        draw.text(
            (38, 330),
            "DDPM forward process  ·  illustrative",
            font=font(11),
            fill=MUTED,
        )
        frames.append(frame)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/media"))
    args = parser.parse_args()
    for name, render, duration in (
        ("cable-dynamics-warm.gif", cable_frames, 66),
        ("pusht-success.gif", pusht_frames, 100),
        ("diffusion-noising-warm.gif", diffusion_frames, 70),
    ):
        save_animation(render(), args.output_dir / name, duration)


if __name__ == "__main__":
    main()
