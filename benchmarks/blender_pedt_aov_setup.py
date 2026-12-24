"""Auto-generated Blender 4.x AOV Pass Setup for VCA-Forcing v1.0 (PEDT)."""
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
        mat = bpy.data.materials.new(name=f"PEDT_Mat_{idx}")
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
scene.render.filepath = "/tmp/pedt_aov_frame.exr"
