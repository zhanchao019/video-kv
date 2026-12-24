"""White-Box Analytic 3D Multi-Channel Sandbox (RGB + Depth + Normal + Canonical_UVW + Irradiance)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .pedt import CanonicalSurfaceBuffer


@dataclass
class AnalyticEllipsoidPrimitive:
    object_id: int
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    radii: Tuple[float, float, float] = (0.55, 0.72, 0.58)
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    proxy_albedo: Tuple[float, float, float] = (0.76, 0.60, 0.52)


@dataclass
class SceneProgramConfig:
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    camera_pos: Tuple[float, float, float] = (0.0, 0.0, 2.6)
    fov_deg: float = 42.0
    key_light_dir: Tuple[float, float, float] = (0.55, 0.50, 0.67)
    key_light_intensity: float = 1.15
    ambient_intensity: float = 0.22
    primitives: List[AnalyticEllipsoidPrimitive] = field(default_factory=list)

    @classmethod
    def default_portrait_program(
        cls,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        key_light_azimuth_deg: float = 35.0,
        key_light_elevation_deg: float = 32.0,
        key_light_intensity: float = 1.15,
    ) -> "SceneProgramConfig":
        az = math.radians(key_light_azimuth_deg)
        el = math.radians(key_light_elevation_deg)
        lx = math.cos(el) * math.sin(az)
        ly = math.sin(el)
        lz = math.cos(el) * math.cos(az)

        ry = math.radians(yaw_deg)
        rx = math.radians(pitch_deg)
        cy, sy = math.cos(ry), math.sin(ry)
        cx, sx = math.cos(rx), math.sin(rx)
        R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        R_head = R_y @ R_x
        pivot = np.array([0.0, -0.15, 0.0], dtype=np.float64)

        def xform(local_pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
            p = pivot + R_head @ (np.asarray(local_pos, dtype=np.float64) - pivot)
            return (float(p[0]), float(p[1]), float(p[2]))

        head_euler = (yaw_deg, pitch_deg, 0.0)
        primitives = [
            AnalyticEllipsoidPrimitive(1, xform((0.0, 0.12, 0.0)), (0.50, 0.66, 0.54), head_euler, (0.80, 0.63, 0.54)),
            AnalyticEllipsoidPrimitive(2, xform((0.0, 0.08, 0.53)), (0.085, 0.15, 0.11), head_euler, (0.82, 0.64, 0.55)),
            AnalyticEllipsoidPrimitive(3, xform((-0.50, 0.10, -0.03)), (0.08, 0.16, 0.11), head_euler, (0.77, 0.59, 0.50)),
            AnalyticEllipsoidPrimitive(4, xform((0.50, 0.10, -0.03)), (0.08, 0.16, 0.11), head_euler, (0.77, 0.59, 0.50)),
            AnalyticEllipsoidPrimitive(5, (0.0, -0.88, -0.05), (0.82, 0.42, 0.42), (0.0, 0.0, 0.0), (0.24, 0.30, 0.42)),
        ]
        return cls(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            key_light_dir=(lx, ly, lz),
            key_light_intensity=key_light_intensity,
            primitives=primitives,
        )


def _rotation_matrix_from_euler(euler_deg: Tuple[float, float, float]) -> np.ndarray:
    yaw, pitch, roll = [math.radians(a) for a in euler_deg]
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(roll), math.sin(roll)
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    R_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R_y @ R_x @ R_z


class AnalyticProgramRenderer:
    def __init__(self, height: int = 96, width: int = 96) -> None:
        self.height = height
        self.width = width

    def render(self, program: SceneProgramConfig) -> CanonicalSurfaceBuffer:
        H, W = self.height, self.width
        aspect = float(W) / float(H)
        tan_half = math.tan(math.radians(program.fov_deg) * 0.5)

        ys = np.linspace(1.0, -1.0, H, dtype=np.float64) * tan_half
        xs = np.linspace(-1.0, 1.0, W, dtype=np.float64) * tan_half * aspect
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        dirs = np.stack([xx, yy, -np.ones_like(xx)], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        cam_origin = np.asarray(program.camera_pos, dtype=np.float64)

        best_t = np.full((H, W), np.inf, dtype=np.float64)
        obj_id_buf = np.zeros((H, W), dtype=np.int32)
        normal_buf = np.zeros((H, W, 3), dtype=np.float64)
        normal_buf[..., 2] = 1.0
        uvw_buf = np.zeros((H, W, 3), dtype=np.float64)
        albedo_buf = np.full((H, W, 3), 0.14, dtype=np.float64)
        hit_pos_buf = np.zeros((H, W, 3), dtype=np.float64)

        uvw_buf[..., 0] = (xx / (tan_half * aspect)) * 0.5 + 0.5
        uvw_buf[..., 1] = (yy / tan_half) * 0.5 + 0.5

        prim_cache = []
        for prim in program.primitives:
            R = _rotation_matrix_from_euler(prim.euler_deg)
            RT = R.T
            center = np.asarray(prim.center, dtype=np.float64)
            radii = np.asarray(prim.radii, dtype=np.float64)
            inv_r = 1.0 / radii
            prim_cache.append((prim, R, RT, center, radii, inv_r))

            oc_world = cam_origin - center
            oc_local = (oc_world @ R) * inv_r
            d_local = (dirs @ R) * inv_r

            a = np.sum(d_local * d_local, axis=-1)
            b = 2.0 * np.sum(d_local * oc_local[None, None, :], axis=-1)
            c = float(np.sum(oc_local * oc_local)) - 1.0
            disc = b * b - 4.0 * a * c

            valid = disc >= 0.0
            if not np.any(valid):
                continue
            sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
            t1 = (-b - sqrt_disc) / (2.0 * a)
            t2 = (-b + sqrt_disc) / (2.0 * a)
            t_hit = np.where(t1 > 1e-4, t1, np.where(t2 > 1e-4, t2, np.inf))

            closer = valid & (t_hit < best_t)
            if not np.any(closer):
                continue

            best_t = np.where(closer, t_hit, best_t)
            obj_id_buf = np.where(closer, prim.object_id, obj_id_buf)

            p_world = cam_origin[None, None, :] + t_hit[..., None] * dirs
            p_local_unit = ((p_world - center) @ R) * inv_r
            p_local_unit /= np.maximum(np.linalg.norm(p_local_unit, axis=-1, keepdims=True), 1e-8)

            n_world = (p_local_unit * inv_r) @ RT
            n_world /= np.maximum(np.linalg.norm(n_world, axis=-1, keepdims=True), 1e-8)

            hit_pos_buf = np.where(closer[..., None], p_world, hit_pos_buf)
            uvw_buf = np.where(closer[..., None], p_local_unit, uvw_buf)
            normal_buf = np.where(closer[..., None], n_world, normal_buf)
            albedo_buf = np.where(
                closer[..., None],
                np.asarray(prim.proxy_albedo, dtype=np.float64)[None, None, :],
                albedo_buf,
            )

        light_dir = np.asarray(program.key_light_dir, dtype=np.float64)
        light_dir /= max(float(np.linalg.norm(light_dir)), 1e-8)

        fg_mask = obj_id_buf > 0
        in_shadow = np.zeros((H, W), dtype=bool)
        if np.any(fg_mask):
            shadow_orig = hit_pos_buf + 1e-3 * normal_buf
            for prim, R, _, center, _, inv_r in prim_cache:
                oc_s = ((shadow_orig - center) @ R) * inv_r
                d_s = (light_dir @ R) * inv_r
                a_s = float(np.sum(d_s * d_s))
                b_s = 2.0 * np.sum(oc_s * d_s[None, None, :], axis=-1)
                c_s = np.sum(oc_s * oc_s, axis=-1) - 1.0
                disc_s = b_s * b_s - 4.0 * a_s * c_s
                t_s = (-b_s - np.sqrt(np.maximum(disc_s, 0.0))) / (2.0 * a_s)
                hit_other = (disc_s >= 0.0) & (t_s > 2e-3) & (obj_id_buf != prim.object_id)
                in_shadow |= fg_mask & hit_other

        ndotl = np.maximum(np.sum(normal_buf * light_dir[None, None, :], axis=-1), 0.0)
        shadow_mult = np.where(in_shadow, 0.25, 1.0)
        key_color = np.array([1.04, 0.99, 0.94], dtype=np.float64)
        sky_fill = np.array([0.85, 0.93, 1.08], dtype=np.float64) * (
            0.5 * (normal_buf[..., 1] + 1.0)
        )[..., None]

        irradiance = np.where(
            fg_mask[..., None],
            program.ambient_intensity * sky_fill
            + (program.key_light_intensity * ndotl * shadow_mult)[..., None] * key_color,
            program.ambient_intensity * np.ones((H, W, 3), dtype=np.float64),
        )
        rgb_proxy = np.clip(albedo_buf * irradiance, 0.0, 1.0)

        return CanonicalSurfaceBuffer(
            rgb_proxy=rgb_proxy,
            depth=best_t,
            normal=normal_buf,
            object_id=obj_id_buf,
            canonical_uvw=uvw_buf,
            irradiance=irradiance,
        )


def generate_blender_bpy_aov_script(output_exr_path: str = "/tmp/pedt_aov_frame.exr") -> str:
    return f'''"""Auto-generated Blender 4.x AOV Pass Setup for VCA-Forcing v1.0 (PEDT)."""
import bpy

scene = bpy.context.scene
scene.render.engine = "CYCLES"
view_layer = scene.view_layers[0]
view_layer.use_pass_z = True
view_layer.use_pass_normal = True
view_layer.use_pass_object_index = True
view_layer.use_pass_diffuse_direct = True
view_layer.use_pass_diffuse_indirect = True

aov_names = [aov.name for aov in view_layer.aovs]
if "Canonical_UVW" not in aov_names:
    aov = view_layer.aovs.add()
    aov.name = "Canonical_UVW"
    aov.type = "COLOR"

for idx, obj in enumerate([o for o in scene.objects if o.type == "MESH"], start=1):
    obj.pass_index = idx
    if not obj.data.materials:
        mat = bpy.data.materials.new(name=f"PEDT_Mat_{{idx}}")
        obj.data.materials.append(mat)
    mat = obj.data.materials[0]
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex_coord = nodes.new("ShaderNodeTexCoord")
    aov_out = nodes.new("ShaderNodeOutputAOV")
    aov_out.aov_name = "Canonical_UVW"
    links.new(tex_coord.outputs["Generated"], aov_out.inputs["Color"])

scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
scene.render.image_settings.color_depth = "32"
scene.render.filepath = "{output_exr_path}"
'''
