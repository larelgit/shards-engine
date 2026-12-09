// The air at half the picture's size, step 3 (camera::air_render): the half-size air laid over the picture. Each
// pixel takes the four texels of the half-size air around it. Where its depth is the depth the four texels' own
// (`air_downsample.wesl`) put there, it lies on their surface and takes them as a bilinear filter would; elsewhere
// an edge of geometry runs among them, and each texel counts as much as its depth is near the pixel's, so the air
// of a wall beyond the edge does not bleed onto the pipe in front of it, nor the pipe's onto the wall. Blended onto
// the picture as Bevy's fog is: the air's light added, the picture behind it dimmed by its alpha.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;

@if(MULTISAMPLED)
@group(1) @binding(0) var depth_texture: texture_depth_multisampled_2d;
@else
@group(1) @binding(0) var depth_texture: texture_depth_2d;
@group(1) @binding(1) var half_depth: texture_2d<f32>;
@group(1) @binding(2) var air: texture_2d<f32>;

// How far the pixel's inverse depth may be from the one the four texels interpolate to, as a share of its own,
// for the pixel to count as on their surface.
const PLANE_TOLERANCE: f32 = 0.02;
// Across an edge, the gap between a texel's depth and the pixel's (as a share of the pixel's) at which the texel
// counts half: a texel a little nearer or farther counts almost fully, one twice that hardly at all.
const DEPTH_TOLERANCE: f32 = 0.05;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let ndc_depth = textureLoad(depth_texture, vec2<i32>(floor(in.position.xy)), 0);
    let depth = -depth_ndc_to_view_z(max(ndc_depth, 1e-7));

    // The half-size texel whose centre is up and to the left of this pixel, and how far the pixel is past it.
    let at = (in.position.xy - view.viewport.xy) * 0.5 - 0.5;
    let base = vec2<i32>(floor(at));
    let past = at - floor(at);
    let last = vec2<i32>(textureDimensions(air)) - vec2(1);

    var plain = vec4(0.0);
    var inverse_depth = 0.0;
    var sum = vec4(0.0);
    var total = 0.0;
    for (var corner = 0; corner < 4; corner += 1) {
        let offset = vec2(corner & 1, corner >> 1u);
        let texel = clamp(base + offset, vec2(0), last);
        let bilinear = select(1.0 - past.x, past.x, offset.x == 1) * select(1.0 - past.y, past.y, offset.y == 1);
        let texel_depth = textureLoad(half_depth, texel, 0).r;
        let value = textureLoad(air, texel, 0);
        plain += bilinear * value;
        inverse_depth += bilinear / texel_depth;
        // Capped so that the weights of a pixel no texel is near (the sky past a thin rail) stay above zero.
        let gap = min(abs(texel_depth - depth) / max(depth, 1e-4), 4.0) / DEPTH_TOLERANCE;
        let weight = bilinear / (1.0 + gap * gap * gap * gap);
        // A texel farther than the pixel marched air behind it too: it gives the pixel only its own depth's share,
        // so a speck nearer than all four (a rivet in front of a lit wall) is not given the wall's air.
        sum += weight * min(1.0, depth / texel_depth) * value;
        total += weight;
    }
    if (abs(inverse_depth * depth - 1.0) <= PLANE_TOLERANCE) {
        return plain;
    }
    return sum / max(total, 1e-30);
}