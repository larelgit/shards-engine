// The air at half the picture's size, step 1 (camera::air_render): the depth of every 2x2 block of the drawn
// picture as one texel, in metres along the view. A block on one surface gives the depth at its centre, so the
// rays of neighbouring texels end alike and the upsample can blend them as smoothly as a surface's own pixels.
// Where an edge of geometry crosses a block, the texels alternate between the nearest and the farthest of their
// four in a checkerboard, so that the upsample finds a near and a far depth among a pixel's four neighbours and
// takes the air of the one at its own depth. Beside it (green) every texel keeps its block's nearest depth, up to
// which the march keeps the air apart: a speck nearer than every texel around it (a rail a pixel wide before a lit
// wall) has the air of its own block's nearest depth, not of the wall's.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;

@if(MULTISAMPLED)
@group(1) @binding(0) var depth_texture: texture_depth_multisampled_2d;
@else
@group(1) @binding(0) var depth_texture: texture_depth_2d;

// The distance along the view of a pixel of the depth buffer (sample 0 under MSAA, as Bevy's fog reads it). The
// sky, at depth 0 under the reversed infinite projection, is a long way off rather than infinitely far, so that
// the upsample's arithmetic stays finite.
fn linear_depth(texel: vec2<i32>) -> f32 {
    let ndc_depth = textureLoad(depth_texture, texel, 0);
    return -depth_ndc_to_view_z(max(ndc_depth, 1e-7));
}

// How far a block's four depths may stray from one plane (in inverse depth, as a share of the nearest's) and how
// many times the nearest the farthest may be before the block is taken for an edge rather than one surface. A
// floor seen so nearly edge-on that its depth runs away farther than that within a block is taken for an edge too:
// its four depths are those of a silhouette along the block's columns, which only the ratio tells from it, and the
// checkerboard still gives the upsample each of its pixels' depths.
const PLANE_TOLERANCE: f32 = 0.02;
const EDGE_RATIO: f32 = 1.5;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let half_texel = vec2<i32>(floor(in.position.xy));
    let origin = vec2<i32>(view.viewport.xy);
    let last = origin + vec2<i32>(view.viewport.zw) - vec2(1);
    let base = origin + 2 * half_texel;

    let a = linear_depth(min(base, last));
    let b = linear_depth(min(base + vec2(1, 0), last));
    let c = linear_depth(min(base + vec2(0, 1), last));
    let d = linear_depth(min(base + vec2(1, 1), last));

    let near = min(min(a, b), min(c, d));
    let far = max(max(a, b), max(c, d));
    // Across a plane the inverse depth runs linearly over the picture: the block's diagonals sum alike, and its
    // centre's inverse depth is the mean of the four.
    let off_plane = abs(1.0 / a + 1.0 / d - 1.0 / b - 1.0 / c) * near;
    var depth = 4.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d);
    if (off_plane > PLANE_TOLERANCE || far > EDGE_RATIO * near) {
        depth = select(far, near, ((half_texel.x + half_texel.y) & 1) == 0);
    }
    return vec4(depth, near, 0.0, 0.0);
}
