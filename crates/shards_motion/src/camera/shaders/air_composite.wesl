// The air at half the picture's size, step 3 (camera::air_render): the half-size air laid over the picture. Each
// pixel takes the four texels of the half-size air around it. Where their depths (`air_downsample.wesl`) lie on one
// plane and the pixel and its neighbours each way lie on it too, it lies on their surface and takes them as a
// bilinear filter would; elsewhere an edge of geometry runs among them, and each texel's two samples, its air to
// its depth and to its block's nearest depth, count as much as their depths are near the pixel's, so the air of a
// wall beyond the edge does not bleed onto the pipe in front of it, nor the pipe's onto the wall. The pixel's own
// block is one of the four, and its nearest depth is no farther than the pixel's: a speck nearer than every texel's
// depth (a rivet before a lit wall) still finds a sample at or in front of its own depth. Blended onto the picture
// as Bevy's fog is: the air's light added, the picture behind it dimmed by its alpha.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;

@if(MULTISAMPLED)
@group(1) @binding(0) var depth_texture: texture_depth_multisampled_2d;
@else
@group(1) @binding(0) var depth_texture: texture_depth_2d;
@group(1) @binding(1) var half_depth: texture_2d<f32>;
@group(1) @binding(2) var air: texture_2d<f32>;
@group(1) @binding(3) var air_near: texture_2d<f32>;

// How far the four texels' inverse depths may stray from one plane (as a share of the nearest's), and the pixel's
// and its neighbours' from that plane (as a share of their own), for the pixel to count as on their surface.
const PLANE_TOLERANCE: f32 = 0.02;
// Across an edge, the gap between a texel's depth and the pixel's (as a share of the pixel's) at which the texel
// counts half: a texel a little nearer or farther counts almost fully, one twice that hardly at all.
const DEPTH_TOLERANCE: f32 = 0.05;

// How much a sample of the air marched to `sample_depth` counts toward a pixel at `depth` across an edge. Capped
// so that the weights of a pixel no sample is near (the sky past a thin rail) stay above zero.
fn depth_weight(sample_depth: f32, depth: f32) -> f32 {
    let gap = min(abs(sample_depth - depth) / max(depth, 1e-4), 4.0) / DEPTH_TOLERANCE;
    return 1.0 / (1.0 + gap * gap * gap * gap);
}

// A sample marched farther than the pixel has air behind the pixel in it too: it gives the pixel only its own
// depth's share of it.
fn depth_share(sample_depth: f32, depth: f32) -> f32 {
    return min(1.0, depth / sample_depth);
}

// One over the distance along the view of a pixel of the depth buffer (sample 0 under MSAA, as Bevy's fog reads it).
fn inverse_depth_at(pixel: vec2<i32>) -> f32 {
    let ndc_depth = textureLoad(depth_texture, pixel, 0);
    return -1.0 / depth_ndc_to_view_z(max(ndc_depth, 1e-7));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(floor(in.position.xy));
    let depth = 1.0 / inverse_depth_at(pixel);
    // A neighbour of the pixel each way, in the drawn picture.
    let final_pixel = vec2<i32>(view.viewport.xy + view.viewport.zw) - vec2(1);
    let across = select(vec2(1), vec2(-1), pixel >= final_pixel);
    let inverse_depth_across = vec2(
        inverse_depth_at(pixel + vec2(across.x, 0)),
        inverse_depth_at(pixel + vec2(0, across.y)),
    );

    // The half-size texel whose centre is up and to the left of this pixel, and how far the pixel is past it.
    let at = (in.position.xy - view.viewport.xy) * 0.5 - 0.5;
    let base = vec2<i32>(floor(at));
    let past = at - floor(at);
    let last = vec2<i32>(textureDimensions(air)) - vec2(1);

    var plain = vec4(0.0);
    var inverse_depth = 0.0;
    // The four texels' inverse depths: the diagonals' sums set against each other, how fast they run each way per
    // texel, and the nearest of their depths.
    var twist = 0.0;
    var slope = vec2(0.0);
    var nearest = 3.4e38;
    var sum = vec4(0.0);
    var total = 0.0;
    for (var corner = 0; corner < 4; corner += 1) {
        let offset = vec2(corner & 1, corner >> 1u);
        let texel = clamp(base + offset, vec2(0), last);
        let bilinear = select(1.0 - past.x, past.x, offset.x == 1) * select(1.0 - past.y, past.y, offset.y == 1);
        let texel_depths = textureLoad(half_depth, texel, 0).rg;
        let value = textureLoad(air, texel, 0);
        let near_value = textureLoad(air_near, texel, 0);
        plain += bilinear * value;
        inverse_depth += bilinear / texel_depths.r;
        twist += select(-1.0, 1.0, offset.x == offset.y) / texel_depths.r;
        slope += (vec2<f32>(offset) - 0.5) / texel_depths.r;
        nearest = min(nearest, texel_depths.r);
        let weight = bilinear * depth_weight(texel_depths.r, depth);
        let near_weight = bilinear * depth_weight(texel_depths.g, depth);
        sum += weight * depth_share(texel_depths.r, depth) * value;
        sum += near_weight * depth_share(texel_depths.g, depth) * near_value;
        total += weight + near_weight;
    }
    // On one plane the texels' inverse depths run linearly over the grid, as the downsample tests a block's four
    // (its diagonals sum alike), and a pixel lies on it where its inverse depth and its neighbours' (half a texel
    // away) are the plane's there. The checkerboard of an edge fails the first; a pixel of another surface that only
    // happens to sit at the plane's depth (a near and a far column of texels, an edge between them) fails the second,
    // its neighbours being off the plane, and is not given the far texels' air.
    let along = inverse_depth + 0.5 * vec2<f32>(across) * slope;
    let off_plane = abs(along / inverse_depth_across - 1.0);
    if (abs(twist) * nearest <= PLANE_TOLERANCE && abs(inverse_depth * depth - 1.0) <= PLANE_TOLERANCE
        && max(off_plane.x, off_plane.y) <= PLANE_TOLERANCE) {
        return plain;
    }
    return sum / max(total, 1e-30);
}