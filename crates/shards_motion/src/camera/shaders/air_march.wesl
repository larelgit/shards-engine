// The air at half the picture's size, step 2 (camera::air_render): the light the air scatters toward the eye, one
// fog volume per draw, at one texel per 2x2 block of the picture. Composited "over" one another in a half-size
// texture, the volumes add up as Bevy's sequential blending onto the picture does.
//
// Forked from Bevy 0.20's `bevy_pbr/src/volumetric_fog/volumetric_fog.wesl` (Copyright (c) Bevy Contributors,
// MIT OR Apache-2.0, the licence of this engine too). The raymarch, the lights, the shadows and the arithmetic are
// Bevy's as they are; what differs is where a ray starts and ends: Bevy rasterises the volume's front faces (or a
// quad at the near plane from inside it) and intersects the back faces' planes, where this pass draws one triangle
// over the half-size texture and intersects the volume's unit cube, and the end is the depth of the texel's block
// (`air_downsample.wesl`) rather than of one pixel. The atmosphere's transmittance (Bevy's `ATMOSPHERE`) is left
// out: no camera of the engine draws one. Beside the air to the block's depth, the same march keeps the air up to
// the block's nearest depth (`AirOut::near`), for a pixel of the block nearer than every texel around it.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::mesh_view_bindings::{globals, lights, view, clustered_lights};
import bevy_pbr::render::mesh_view_types::{
    DIRECTIONAL_LIGHT_FLAGS_VOLUMETRIC_BIT,
    POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    POINT_LIGHT_FLAGS_VOLUMETRIC_BIT,
    POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE,
};
import bevy_pbr::render::shadow_sampling::{
    sample_shadow_map_hardware,
    sample_shadow_cubemap,
    sample_shadow_map,
    SPOT_SHADOW_TEXEL_SIZE
};
import bevy_pbr::render::shadows::{get_cascade_index, world_to_directional_light_local};
import bevy_pbr::render::utils::interleaved_gradient_noise;
import bevy_pbr::render::view_transformations::{
    frag_coord_to_ndc,
    position_ndc_to_view,
    position_ndc_to_world,
    position_view_to_world
};
import bevy_render::maths::orthonormalize;
import bevy_pbr::render::clustered_forward as clustering;
import bevy_pbr::render::pbr_lighting::getDistanceAttenuation;

/// One fog volume as this view sees it (`AirVolumeUniform`). Bevy's `VolumetricFog` uniform with the volume's
/// transform from view space in place of its hull's clip transform and far planes.
struct AirVolume {
    local_from_view: mat4x4<f32>,
    uvw_from_world: mat4x4<f32>,
    fog_color: vec3<f32>,
    light_tint: vec3<f32>,
    ambient_color: vec3<f32>,
    ambient_intensity: f32,
    step_count: u32,
    bounding_radius: f32,
    absorption: f32,
    scattering: f32,
    density_factor: f32,
    density_texture_offset: vec3<f32>,
    scattering_asymmetry: f32,
    light_intensity: f32,
    jitter_strength: f32,
}

@group(1) @binding(0) var<uniform> volumetric_fog: AirVolume;
@group(1) @binding(1) var half_depth: texture_2d<f32>;

@if(DENSITY_TEXTURE) {
@group(1) @binding(2) var density_texture: texture_3d<f32>;
@group(1) @binding(3) var density_sampler: sampler;
}

/// 1 / (4π)
const FRAC_4_PI: f32 = 0.07957747154594767;

/// The air along a texel's ray, to its block's depth and to its block's nearest depth, each as Bevy's fog returns
/// it: the light scattered toward the eye and, in alpha, how much of what is behind it the air hides.
struct AirOut {
    @location(0) air: vec4<f32>,
    @location(1) near: vec4<f32>,
}

/// The share of a step of the march that lies before the block's nearest depth, `near_steps` steps along the ray:
/// each step stands for the stretch from its sample to the next.
fn near_share(near_steps: f32, step: u32) -> f32 {
    return clamp(near_steps - f32(step), 0.0, 1.0);
}

/// The common Henyey-Greenstein asymmetric phase function (Bevy's).
fn henyey_greenstein(neg_LdotV: f32) -> f32 {
    let g = volumetric_fog.scattering_asymmetry;
    let denom = 1.0 + g * g - 2.0 * g * neg_LdotV;
    return FRAC_4_PI * (1.0 - g * g) / (denom * sqrt(denom));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> AirOut {
    // Unpack the `volumetric_fog` settings.
    let uvw_from_world = volumetric_fog.uvw_from_world;
    let fog_color = volumetric_fog.fog_color;
    let ambient_color = volumetric_fog.ambient_color;
    let ambient_intensity = volumetric_fog.ambient_intensity;
    let step_count = volumetric_fog.step_count;
    let bounding_radius = volumetric_fog.bounding_radius;
    let absorption = volumetric_fog.absorption;
    let scattering = volumetric_fog.scattering;
    let density_factor = volumetric_fog.density_factor;
    let density_texture_offset = volumetric_fog.density_texture_offset;
    let light_tint = volumetric_fog.light_tint;
    let light_intensity = volumetric_fog.light_intensity;
    let jitter_strength = volumetric_fog.jitter_strength;

    // Unpack the view.
    let exposure = view.exposure;

    // This texel stands for a 2x2 block of the picture: its ray goes through the block's centre, and the lights'
    // clusters and the shadows are looked up as for a pixel there. The last block of an odd-sized picture is one
    // pixel wide or tall: its ray goes through that pixel's centre, inside the picture.
    let position = in.position;
    let half_texel = vec2<i32>(floor(position.xy));
    let block_centre = min(2.0 * floor(position.xy) + 1.0, view.viewport.zw - 0.5);
    let frag_coord = vec4(view.viewport.xy + block_centre, 0.0, 1.0);

    // The ray (Bevy's), from the eye through the near plane at this point.
    let Rd_ndc = vec3(frag_coord_to_ndc(frag_coord).xy, 1.0);
    let near_pos = position_ndc_to_view(Rd_ndc);
    let Rd_view = normalize(near_pos);
    let Rd_world = normalize(position_ndc_to_world(Rd_ndc) - view.world_position);

    // Where the ray is inside the volume's unit cube, in distances along it: from where it enters the cube (or the
    // near plane, from inside it), as Bevy's front faces or near quad start it, to where it leaves. A ray parallel
    // to a pair of faces misses the cube if it runs outside them and is not bounded by them if it runs between.
    let local_origin = (volumetric_fog.local_from_view * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    let local_direction = (volumetric_fog.local_from_view * vec4(Rd_view, 0.0)).xyz;
    let parallel = abs(local_direction) < vec3(1e-7);
    if (any(parallel & (abs(local_origin) > vec3(0.5)))) {
        return AirOut(vec4(0.0), vec4(0.0));
    }
    let safe_direction = select(local_direction, vec3(1.0), parallel);
    let t_a = select((vec3(-0.5) - local_origin) / safe_direction, vec3(-1e30), parallel);
    let t_b = select((vec3(0.5) - local_origin) / safe_direction, vec3(1e30), parallel);
    let t_enter = max(max(min(t_a.x, t_b.x), min(t_a.y, t_b.y)), min(t_a.z, t_b.z));
    let t_leave = min(min(max(t_a.x, t_b.x), max(t_a.y, t_b.y)), max(t_a.z, t_b.z));
    let t_start = max(t_enter, length(near_pos));
    if (t_leave <= t_start) {
        return AirOut(vec4(0.0), vec4(0.0));
    }
    let view_start_pos = Rd_view * t_start;

    // Bevy's depths along the view: the end is the nearer of where the ray leaves the volume and the block's depth.
    let block_depths = textureLoad(half_depth, half_texel, 0).rg;
    let view_end_depth_from_buffer = block_depths.r;
    let end_depth_view = min(-(Rd_view * t_leave).z, view_end_depth_from_buffer);

    // We assume world and view have the same scale here.
    let start_depth_view = -view_start_pos.z;

    let ray_length_view = max(0.0, end_depth_view - start_depth_view);
    // If the end is behind the start of the first opaque pixel, then we know it
    // is occluded, and we don't need to render it
    if (ray_length_view == 0.0) {
        return AirOut(vec4(0.0), vec4(0.0));
    }
    let inv_step_count = 1.0 / f32(step_count);
    let step_size_world = ray_length_view * inv_step_count;
    // How far along the ray the block's nearest depth is, in the length along the view and in steps.
    let near_length_view = clamp(block_depths.g - start_depth_view, 0.0, ray_length_view);
    let near_steps = near_length_view / step_size_world;

    let directional_light_count = lights.n_directional_lights;

    var Ro_world = position_view_to_world(view_start_pos.xyz);

    // Offset by jitter.
    let jitter = interleaved_gradient_noise(position.xy, globals.frame_count) * jitter_strength;
    Ro_world += Rd_world * jitter;

    // Use Beer's law again to accumulate the ambient light all along the path.
    var accumulated_color = exp(-ray_length_view * (absorption + scattering)) * ambient_color *
        ambient_intensity;
    // The same, and all that follows, up to the block's nearest depth: none where that is before the volume.
    var near_color = select(
        vec3(0.0),
        exp(-near_length_view * (absorption + scattering)) * ambient_color * ambient_intensity,
        near_length_view > 0.0
    );

    // This is the amount of the background that shows through. We're actually
    // going to recompute this over and over again for each directional light,
    // coming up with the same values each time.
    var background_alpha = 1.0;
    var near_alpha = 1.0;

    // If we have a density texture, transform to its local space.
    @if(DENSITY_TEXTURE)
    let Ro_uvw = (uvw_from_world * vec4(Ro_world, 1.0)).xyz;
    @if(DENSITY_TEXTURE)
    let Rd_step_uvw = mat3x3(uvw_from_world[0].xyz, uvw_from_world[1].xyz, uvw_from_world[2].xyz) *
        (Rd_world * step_size_world);

    for (var light_index = 0u; light_index < directional_light_count; light_index += 1u) {
        // Volumetric lights are all sorted first, so the first time we come to
        // a non-volumetric light, we know we've seen them all.
        let light = &lights.directional_lights[light_index];
        if (((*light).flags & DIRECTIONAL_LIGHT_FLAGS_VOLUMETRIC_BIT) == 0) {
            break;
        }

        let L = (*light).direction_to_light.xyz;

        // Offset the depth value by the bias.
        let depth_offset = (*light).shadow_depth_bias * L;

        // Compute phase, which determines the fraction of light that's
        // scattered toward the camera instead of away from it.
        let neg_LdotV = dot(normalize(L), Rd_world);
        let phase = henyey_greenstein(neg_LdotV);

        // Reset `background_alpha` for a new raymarch.
        background_alpha = 1.0;
        near_alpha = 1.0;

        // Start raymarching.
        for (var step = 0u; step < step_count; step += 1u) {
            // As an optimization, break if we've gotten too dark.
            if (background_alpha < 0.001) {
                break;
            }

            // Calculate where we are in the ray.
            let P_world = Ro_world + Rd_world * f32(step) * step_size_world;
            let P_view = view_start_pos + Rd_view * f32(step) * step_size_world;

            var density = density_factor;
            // Take the density texture into account, if there is one.
            @if(DENSITY_TEXTURE)
            let P_uvw = Ro_uvw + Rd_step_uvw * f32(step);
            @if(DENSITY_TEXTURE)
            if (all(P_uvw >= vec3(0.0)) && all(P_uvw <= vec3(1.0))) {
                density *= textureSampleLevel(density_texture, density_sampler, P_uvw + density_texture_offset, 0.0).r;
            } else {
                density = 0.0;
            }

            // Calculate absorption (amount of light absorbed by the fog) and
            // out-scattering (amount of light the fog scattered away).
            let sample_attenuation = exp(-step_size_world * density * (absorption + scattering));

            // Process absorption and out-scattering.
            background_alpha *= sample_attenuation;
            let share = near_share(near_steps, step);
            near_alpha *= exp(-step_size_world * share * density * (absorption + scattering));

            // Prepare to sample the shadow map.
            let cascade_index = get_cascade_index(light_index, P_view.z);
            let light_local = world_to_directional_light_local(
                light_index,
                cascade_index,
                vec4(P_world + depth_offset, 1.0)
            );

            // If we're outside the shadow map entirely, local light attenuation
            // is zero.
            var local_light_attenuation = f32(light_local.w != 0.0);

            // Otherwise, sample the shadow map to determine whether, and by how
            // much, this sample is in the light.
            if (local_light_attenuation != 0.0) {
                let array_index = i32((*light).depth_texture_base_index + cascade_index);
                local_light_attenuation =
                    sample_shadow_map_hardware(light_local.xy, light_local.z, array_index);
            }

            if (local_light_attenuation != 0.0) {
                let light_attenuation = exp(-density * bounding_radius * (absorption + scattering));
                let light_factors_per_step = fog_color * light_tint * light_attenuation *
                    scattering * density * step_size_world * light_intensity * exposure;

                // Modulate the factor we calculated above by the phase, fog color,
                // light color, light tint.
                let light_color_per_step = (*light).color.rgb * phase * light_factors_per_step;

                // Accumulate the light.
                accumulated_color += light_color_per_step * local_light_attenuation *
                    background_alpha;
                near_color += light_color_per_step * local_light_attenuation * share * near_alpha;
            }
        }
    }

    // Point lights and Spot lights
    let is_orthographic = view.clip_from_view[3].w == 1.0;

    // Reset `background_alpha` for a new raymarch.
    background_alpha = 1.0;
    near_alpha = 1.0;

    // Start raymarching.
    for (var step = 0u; step < step_count; step += 1u) {
        // As an optimization, break if we've gotten too dark.
        if (background_alpha < 0.001) {
            break;
        }

        // Calculate where we are in the ray.
        let P_world = Ro_world + Rd_world * f32(step) * step_size_world;
        let P_view = view_start_pos + Rd_view * f32(step) * step_size_world;

        var density = density_factor;
        // Take the density texture into account, if there is one.
        @if(DENSITY_TEXTURE)
        let P_uvw = Ro_uvw + Rd_step_uvw * f32(step);
        @if(DENSITY_TEXTURE)
        if (all(P_uvw >= vec3(0.0)) && all(P_uvw <= vec3(1.0))) {
            density *= textureSampleLevel(density_texture, density_sampler, P_uvw + density_texture_offset, 0.0).r;
        } else {
            density = 0.0;
        }

        var sample_color = vec3(0.0);

        let cluster_index = clustering::view_fragment_cluster_index(frag_coord.xy, P_view.z, is_orthographic);
        var clusterable_object_index_ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);
        for (var i: u32 = clusterable_object_index_ranges.first_point_light_index_offset;
            i < clusterable_object_index_ranges.first_rect_light_index_offset;
            i = i + 1u)
        {
            let light_id = clustering::get_clusterable_object_id(i);
            let light = &clustered_lights.data[light_id];
            if (((*light).flags & POINT_LIGHT_FLAGS_VOLUMETRIC_BIT) == 0) {
                continue;
            }

            let light_to_frag = (*light).position_radius.xyz - P_world;
            let distance_square = dot(light_to_frag, light_to_frag);
            let distance_atten = getDistanceAttenuation(distance_square, (*light).color_inverse_square_range.w);
            var local_light_attenuation = distance_atten;
            if (i < clusterable_object_index_ranges.first_spot_light_index_offset) {
                var shadow: f32 = 1.0;
                if (((*light).flags & POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
                    shadow = fetch_point_shadow_without_normal(light_id, vec4(P_world, 1.0), frag_coord.xy);
                }
                local_light_attenuation *= shadow;
            } else {
                // spot light attenuation
                // reconstruct spot dir from x/z and y-direction flag
                var spot_dir = vec3<f32>((*light).light_custom_data.x, 0.0, (*light).light_custom_data.y);
                spot_dir.y = sqrt(max(0.0, 1.0 - spot_dir.x * spot_dir.x - spot_dir.z * spot_dir.z));
                if ((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u {
                    spot_dir.y = -spot_dir.y;
                }

                // calculate attenuation based on filament formula https://google.github.io/filament/Filament.md.html#listing_glslpunctuallight
                // spot_scale and spot_offset have been precomputed
                // note we normalize here to get "l" from the filament listing. spot_dir is already normalized
                let cd = dot(-spot_dir, normalize(light_to_frag));
                let attenuation = saturate(cd * (*light).light_custom_data.z + (*light).light_custom_data.w);
                let spot_attenuation = attenuation * attenuation;

                var shadow: f32 = 1.0;
                if (((*light).flags & POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
                    shadow = fetch_spot_shadow_without_normal(light_id, vec4(P_world, 1.0), frag_coord.xy);
                }
                local_light_attenuation *= spot_attenuation * shadow;
            }

            let light_attenuation = exp(-density * bounding_radius * (absorption + scattering));
            let light_factors_per_step = fog_color * light_tint * light_attenuation *
                scattering * density * step_size_world * light_intensity * exposure;

            // Modulate the factor we calculated above by the phase, fog color,
            // light color, light tint.
            let light_color_per_step = (*light).color_inverse_square_range.rgb * light_factors_per_step;

            // Accumulate the light.
            sample_color += light_color_per_step * local_light_attenuation;
        }

        // Calculate absorption (amount of light absorbed by the fog) and
        // out-scattering (amount of light the fog scattered away).
        let sample_attenuation = exp(-step_size_world * density * (absorption + scattering));

        // Process absorption and out-scattering.
        background_alpha *= sample_attenuation;
        accumulated_color += sample_color * background_alpha;
        let share = near_share(near_steps, step);
        near_alpha *= exp(-step_size_world * share * density * (absorption + scattering));
        near_color += sample_color * share * near_alpha;
    }

    // We're done! Return the color with alpha so it can be blended onto the
    // render target.
    return AirOut(vec4(accumulated_color, 1.0 - background_alpha), vec4(near_color, 1.0 - near_alpha));
}

fn fetch_point_shadow_without_normal(light_id: u32, frag_position: vec4<f32>, frag_coord_xy: vec2<f32>) -> f32 {
    let light = &clustered_lights.data[light_id];

    // because the shadow maps align with the axes and the frustum planes are at 45 degrees
    // we can get the worldspace depth by taking the largest absolute axis
    let surface_to_light = (*light).position_radius.xyz - frag_position.xyz;
    let surface_to_light_abs = abs(surface_to_light);
    let distance_to_light = max(surface_to_light_abs.x, max(surface_to_light_abs.y, surface_to_light_abs.z));

    // The normal bias here is already scaled by the texel size at 1 world unit from the light.
    // The texel size increases proportionally with distance from the light so multiplying by
    // distance to light scales the normal bias to the texel size at the fragment distance.
    let depth_offset = (*light).shadow_depth_bias * normalize(surface_to_light.xyz);
    let offset_position = frag_position.xyz + depth_offset;

    // similar largest-absolute-axis trick as above, but now with the offset fragment position
    let frag_ls = offset_position.xyz - (*light).position_radius.xyz;
    let abs_position_ls = abs(frag_ls);
    let major_axis_magnitude = max(abs_position_ls.x, max(abs_position_ls.y, abs_position_ls.z));

    // NOTE: These simplifications come from multiplying:
    // projection * vec4(0, 0, -major_axis_magnitude, 1.0)
    // and keeping only the terms that have any impact on the depth.
    // Projection-agnostic approach:
    let zw = -major_axis_magnitude * (*light).light_custom_data.xy + (*light).light_custom_data.zw;
    let depth = zw.x / zw.y;

    // Do the lookup, using HW PCF and comparison. Cubemaps assume a left-handed coordinate space,
    // so we have to flip the z-axis when sampling.
    let flip_z = vec3(1.0, 1.0, -1.0);
    return sample_shadow_cubemap(frag_ls * flip_z, distance_to_light, depth, light_id, frag_coord_xy);
}

fn fetch_spot_shadow_without_normal(light_id: u32, frag_position: vec4<f32>, frag_coord_xy: vec2<f32>) -> f32 {
    let light = &clustered_lights.data[light_id];

    let surface_to_light = (*light).position_radius.xyz - frag_position.xyz;

    // construct the light view matrix
    var spot_dir = vec3<f32>((*light).light_custom_data.x, 0.0, (*light).light_custom_data.y);
    // reconstruct spot dir from x/z and y-direction flag
    spot_dir.y = sqrt(max(0.0, 1.0 - spot_dir.x * spot_dir.x - spot_dir.z * spot_dir.z));
    if (((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u) {
        spot_dir.y = -spot_dir.y;
    }

    // view matrix z_axis is the reverse of transform.forward()
    let fwd = -spot_dir;
    let offset_position =
        -surface_to_light
        + ((*light).shadow_depth_bias * normalize(surface_to_light));

    let light_inv_rot = orthonormalize(fwd);

    // because the matrix is a pure rotation matrix, the inverse is just the transpose, and to calculate
    // the product of the transpose with a vector we can just post-multiply instead of pre-multiplying.
    // this allows us to keep the matrix construction code identical between CPU and GPU.
    let projected_position = offset_position * light_inv_rot;

    // divide xy by perspective matrix "f" and by -projected.z (projected.z is -projection matrix's w)
    // to get ndc coordinates
    let f_div_minus_z = 1.0 / ((*light).spot_light_tan_angle * -projected_position.z);
    let shadow_xy_ndc = projected_position.xy * f_div_minus_z;
    // convert to uv coordinates
    let shadow_uv = shadow_xy_ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);

    // 0.1 must match POINT_LIGHT_NEAR_Z
    let depth = 0.1 / -projected_position.z;

    return sample_shadow_map(
        shadow_uv,
        depth,
        i32(light_id) + lights.spot_light_shadowmap_offset,
        frag_coord_xy,
        SPOT_SHADOW_TEXEL_SIZE
    );
}
