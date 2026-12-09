//! The air at half the picture's size: Bevy 0.20's volumetric fog, drawn at one texel per 2x2 block of the picture
//! and laid over it with an upsample that keeps to the edges of geometry.
//!
//! Bevy draws the fog at full size, one ray per pixel and `step_count` lights-and-shadows lookups along it, for
//! every volume: at 2560x1440 in a room with ten lamps lighting the air that was most of the frame. It has no
//! setting for a smaller size, so this module takes the fog over in the render world (Bevy's plugin is left in
//! place, and finds nothing to draw) and draws it in three fullscreen passes of its own:
//!
//! 1. `air_downsample.wesl`: the depth of each 2x2 block of the drawn picture, as a distance along the view: the
//!    depth at the block's centre where the four lie on one surface, and where an edge of geometry crosses the
//!    block the nearest and the farthest of the four in a checkerboard; beside it, the nearest of the four;
//! 2. `air_march.wesl`: Bevy's raymarch, its arithmetic unchanged, once per volume into a half-size texture, each
//!    ray ending at its block's depth and the volumes blended "over" one another as Bevy blends them onto the
//!    picture; the same march keeps the air up to the block's nearest depth in a second texture;
//! 3. `air_composite.wesl`: each pixel takes the four nearest texels of that texture, bilinearly where their depths
//!    lie on one plane and it and its neighbours on it, and elsewhere weighted by how near each one's depth, and its
//!    block's nearest depth, is to its own (so the air beyond an edge does not bleed onto what is in front of it,
//!    even onto a speck nearer than every texel around it), and blends the result onto the picture as Bevy's fog
//!    does.
//!
//! What a game sets is what it set before: `VolumetricFog` on the camera, `FogVolume`s, `VolumetricLight` on lamps.
//! A camera without `VolumetricFog`, or a world without a lamp that lights the air, draws nothing here, as in Bevy.
//!
//! The render-world code follows Bevy's `bevy_pbr/src/volumetric_fog/render.rs` (Copyright (c) Bevy Contributors,
//! MIT OR Apache-2.0, the licence of this engine too): the uniform's fields and arithmetic, the pipelines' shader
//! definitions and blend, and the way the node binds the view.

use bevy::asset::{embedded_asset, load_embedded_asset, AssetId};
use bevy::camera::Camera3d;
use bevy::color::{ColorToComponents as _, LinearRgba};
use bevy::core_pipeline::{Core3d, Core3dSystems, FullscreenShader};
use bevy::light::{FogVolume, VolumetricFog};
use bevy::math::{vec4, Affine3A, Mat4, Vec3, Vec3A};
use bevy::pbr::{MeshPipelineSystems, MeshPipelineViewLayoutKey, MeshPipelineViewLayouts, MeshViewBindGroup, ViewKeyCache};
use bevy::prelude::*;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{
    sampler, texture_2d, texture_3d, texture_depth_2d, texture_depth_2d_multisampled, uniform_buffer,
};
use bevy::render::render_resource::{
    BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindingResource, BlendComponent,
    BlendFactor, BlendOperation, BlendState, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    DynamicBindGroupEntries, DynamicUniformBuffer, Extent3d, FragmentState, LoadOp, Operations, PipelineCache,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor, SamplerBindingType, ShaderStages,
    ShaderType, SpecializedRenderPipeline, SpecializedRenderPipelines, StoreOp, TextureDescriptor, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::{CachedTexture, GpuImage, TextureCache};
use bevy::render::view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::Shader;

pub(super) fn plugin(app: &mut App) {
    app.add_plugins(AirAtHalfSize);
}

struct AirAtHalfSize;

impl Plugin for AirAtHalfSize {
    fn build(&self, _: &mut App) {}

    /// Once the render app is there (headless there is none), and Bevy's fog plugin with it.
    fn finish(&self, app: &mut App) {
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        embedded_asset!(app, "shaders/air_downsample.wesl");
        embedded_asset!(app, "shaders/air_march.wesl");
        embedded_asset!(app, "shaders/air_composite.wesl");
        app.sub_app_mut(RenderApp)
            .init_gpu_resource::<SpecializedRenderPipelines<AirPipeline>>()
            .init_gpu_resource::<AirUniforms>()
            .add_systems(RenderStartup, init_air_pipeline.after(MeshPipelineSystems))
            .add_systems(
                Render,
                (
                    take_over_the_fog.in_set(RenderSystems::PrepareAssets),
                    prepare_air.in_set(RenderSystems::PrepareResources),
                ),
            )
            .add_systems(Core3d, draw_air.after(Core3dSystems::MainPass).before(Core3dSystems::EarlyPostProcess));
    }
}

/// A view's `VolumetricFog`, moved here from Bevy's component so that Bevy's systems pass the view by.
#[derive(Component, Clone, Copy)]
struct AirView(VolumetricFog);

/// What a view with air draws it with this frame.
#[derive(Component)]
struct AirViewResources {
    downsample: CachedRenderPipelineId,
    march: CachedRenderPipelineId,
    march_density: CachedRenderPipelineId,
    composite: CachedRenderPipelineId,
    /// Each volume's offset in [`AirUniforms`], and its density texture if it has one.
    volumes: Vec<(u32, Option<AssetId<Image>>)>,
    half_depth: CachedTexture,
    air: CachedTexture,
    /// The air up to each block's nearest depth.
    air_near: CachedTexture,
}

/// One fog volume as one view sees it: Bevy's `VolumetricFogUniform`, with the volume's transform from view space
/// (`air_march.wesl` intersects its unit cube) in place of the hull's clip transform and far planes. The fields are
/// in the order of the shader's `AirVolume`.
#[derive(ShaderType)]
struct AirVolumeUniform {
    local_from_view: Mat4,
    uvw_from_world: Mat4,
    fog_color: Vec3,
    light_tint: Vec3,
    ambient_color: Vec3,
    ambient_intensity: f32,
    step_count: u32,
    bounding_radius: f32,
    absorption: f32,
    scattering: f32,
    density_factor: f32,
    density_texture_offset: Vec3,
    scattering_asymmetry: f32,
    light_intensity: f32,
    jitter_strength: f32,
}

#[derive(Resource, Default, Deref, DerefMut)]
struct AirUniforms(DynamicUniformBuffer<AirVolumeUniform>);

/// From the volume's 1x1x1 local space to its density texture's UVW space (Bevy's).
const UVW_FROM_LOCAL: Mat4 = Mat4::from_cols(
    vec4(1.0, 0.0, 0.0, 0.0),
    vec4(0.0, 1.0, 0.0, 0.0),
    vec4(0.0, 0.0, 1.0, 0.0),
    vec4(0.5, 0.5, 0.5, 1.0),
);

/// A block's depth where the march ends (red) and its nearest depth (green).
const HALF_DEPTH_FORMAT: TextureFormat = TextureFormat::Rg32Float;
const AIR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

#[derive(Resource)]
struct AirPipeline {
    mesh_view_layouts: MeshPipelineViewLayouts,
    fullscreen: VertexState,
    downsample_shader: Handle<Shader>,
    march_shader: Handle<Shader>,
    composite_shader: Handle<Shader>,
    /// By multisampling: off, on.
    downsample_layouts: [BindGroupLayoutDescriptor; 2],
    /// By density texture: without, with.
    march_layouts: [BindGroupLayoutDescriptor; 2],
    /// By multisampling: off, on.
    composite_layouts: [BindGroupLayoutDescriptor; 2],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum AirPass {
    Downsample,
    March { density: bool },
    Composite,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct AirPipelineKey {
    view: MeshPipelineViewLayoutKey,
    pass: AirPass,
    target_format: TextureFormat,
}

fn init_air_pipeline(
    mut commands: Commands,
    mesh_view_layouts: Res<MeshPipelineViewLayouts>,
    fullscreen: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    let depth = |multisampled: bool| {
        if multisampled {
            texture_depth_2d_multisampled()
        } else {
            texture_depth_2d()
        }
    };
    let unfilterable = || texture_2d(TextureSampleType::Float { filterable: false });
    let downsample_layouts = [false, true].map(|multisampled| {
        BindGroupLayoutDescriptor::new(
            "air downsample",
            &BindGroupLayoutEntries::single(ShaderStages::FRAGMENT, depth(multisampled)),
        )
    });
    let march_layouts = [false, true].map(|density| {
        let mut entries = BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (uniform_buffer::<AirVolumeUniform>(true), unfilterable()),
        )
        .to_vec();
        if density {
            entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                (
                    (2, texture_3d(TextureSampleType::Float { filterable: true })),
                    (3, sampler(SamplerBindingType::Filtering)),
                ),
            ));
        }
        BindGroupLayoutDescriptor::new(if density { "air march, density" } else { "air march" }, &entries)
    });
    let composite_layouts = [false, true].map(|multisampled| {
        BindGroupLayoutDescriptor::new(
            "air composite",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (depth(multisampled), unfilterable(), unfilterable(), unfilterable()),
            ),
        )
    });
    commands.insert_resource(AirPipeline {
        mesh_view_layouts: mesh_view_layouts.clone(),
        fullscreen: fullscreen.to_vertex_state(),
        downsample_shader: load_embedded_asset!(asset_server.as_ref(), "shaders/air_downsample.wesl"),
        march_shader: load_embedded_asset!(asset_server.as_ref(), "shaders/air_march.wesl"),
        composite_shader: load_embedded_asset!(asset_server.as_ref(), "shaders/air_composite.wesl"),
        downsample_layouts,
        march_layouts,
        composite_layouts,
    });
}

impl SpecializedRenderPipeline for AirPipeline {
    type Key = AirPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let multisampled = key.view.contains(MeshPipelineViewLayoutKey::MULTISAMPLED);
        let mut shader_defs = Vec::new();
        if multisampled {
            shader_defs.push("MULTISAMPLED".into());
        }
        // The march adds the light to what is behind it and dims that by its alpha, Bevy's blend onto the picture,
        // so that the volumes add up in the half-size texture as they would on the picture; the composite then
        // blends that onto the picture the same way.
        let over = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        };
        let target = |format, blend| Some(ColorTargetState { format, blend, write_mask: ColorWrites::ALL });
        let (label, shader, layout, targets) = match key.pass {
            AirPass::Downsample => (
                "air downsample pipeline",
                &self.downsample_shader,
                &self.downsample_layouts[usize::from(multisampled)],
                vec![target(HALF_DEPTH_FORMAT, None)],
            ),
            AirPass::March { density } => {
                // Hardware 2x2 filtering of the shadow maps, as Bevy's fog has.
                shader_defs.push("SHADOW_FILTER_METHOD_HARDWARE_2X2".into());
                if density {
                    shader_defs.push("DENSITY_TEXTURE".into());
                }
                let blend = Some(BlendState { color: over, alpha: over });
                (
                    "air march pipeline",
                    &self.march_shader,
                    &self.march_layouts[usize::from(density)],
                    vec![target(AIR_FORMAT, blend), target(AIR_FORMAT, blend)],
                )
            }
            AirPass::Composite => (
                "air composite pipeline",
                &self.composite_shader,
                &self.composite_layouts[usize::from(multisampled)],
                vec![target(
                    key.target_format,
                    Some(BlendState {
                        color: over,
                        alpha: BlendComponent {
                            src_factor: BlendFactor::Zero,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                )],
            ),
        };
        RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: vec![self.mesh_view_layouts.get_view_layout(key.view).main_layout, layout.clone()],
            vertex: self.fullscreen.clone(),
            fragment: Some(FragmentState { shader: shader.clone(), shader_defs, targets, ..default() }),
            ..default()
        }
    }
}

/// Moves each view's `VolumetricFog`, extracted afresh by Bevy every frame, to [`AirView`]: Bevy's prepare systems
/// and node then pass the view by, and this module's draw it. A view whose fog Bevy did not extract this frame (no
/// fog on the camera, or no lamp lighting the air) loses its air here too. The depth buffer is made readable, as
/// Bevy's fog makes it.
fn take_over_the_fog(world: &mut World) {
    let mut gone = world.query_filtered::<Entity, (With<AirView>, Without<VolumetricFog>)>();
    let gone: Vec<Entity> = gone.iter(world).collect();
    for entity in gone {
        world.entity_mut(entity).remove::<(AirView, AirViewResources)>();
    }
    let mut fogs = world.query::<(Entity, &VolumetricFog)>();
    let fogs: Vec<(Entity, VolumetricFog)> = fogs.iter(world).map(|(entity, fog)| (entity, *fog)).collect();
    if fogs.is_empty() {
        return;
    }
    for (entity, fog) in fogs {
        world.entity_mut(entity).remove::<VolumetricFog>().insert(AirView(fog));
    }
    let mut cameras = world.query::<&mut Camera3d>();
    for mut camera in cameras.iter_mut(world) {
        camera.depth_texture_usages.0 |= TextureUsages::TEXTURE_BINDING.bits();
    }
}

#[allow(clippy::too_many_arguments, reason = "a Bevy system: one parameter per thing it reads")]
fn prepare_air(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<AirPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<AirPipeline>>,
    mut uniforms: ResMut<AirUniforms>,
    mut texture_cache: ResMut<TextureCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    view_key_cache: Res<ViewKeyCache>,
    views: Query<(Entity, &ExtractedView, &AirView)>,
    volumes: Query<(&FogVolume, &GlobalTransform)>,
) {
    let local_from_world: Vec<(&FogVolume, Affine3A)> =
        volumes.iter().map(|(volume, transform)| (volume, transform.affine().inverse())).collect();
    let writer = uniforms.get_writer(views.iter().len() * local_from_world.len(), &device, &queue);
    let Some(mut writer) = writer else {
        for (entity, ..) in &views {
            commands.entity(entity).remove::<AirViewResources>();
        }
        return;
    };
    for (entity, view, AirView(fog)) in &views {
        let Some(view_key) = view_key_cache.get(&view.retained_view_entity) else {
            commands.entity(entity).remove::<AirViewResources>();
            continue;
        };
        let view_key: MeshPipelineViewLayoutKey = (*view_key).into();
        let mut specialize = |pass| {
            pipelines.specialize(
                &pipeline_cache,
                &pipeline,
                AirPipelineKey { view: view_key, pass, target_format: view.target_format },
            )
        };
        let (downsample, march, march_density, composite) = (
            specialize(AirPass::Downsample),
            specialize(AirPass::March { density: false }),
            specialize(AirPass::March { density: true }),
            specialize(AirPass::Composite),
        );

        let world_from_view = view.world_from_view.affine();
        let volumes = local_from_world
            .iter()
            .map(|(volume, local_from_world)| {
                let local_from_view = *local_from_world * world_from_view;
                let bounding_radius = local_from_view.inverse().transform_vector3a(Vec3A::splat(0.5)).length();
                let offset = writer.write(&AirVolumeUniform {
                    local_from_view: Mat4::from(local_from_view),
                    uvw_from_world: UVW_FROM_LOCAL * Mat4::from(*local_from_world),
                    fog_color: volume.fog_color.to_linear().to_vec3(),
                    light_tint: volume.light_tint.to_linear().to_vec3(),
                    ambient_color: fog.ambient_color.to_linear().to_vec3(),
                    ambient_intensity: fog.ambient_intensity,
                    step_count: fog.step_count,
                    bounding_radius,
                    absorption: volume.absorption,
                    scattering: volume.scattering,
                    density_factor: volume.density_factor,
                    density_texture_offset: volume.density_texture_offset,
                    scattering_asymmetry: volume.scattering_asymmetry,
                    light_intensity: volume.light_intensity,
                    jitter_strength: fog.jitter,
                });
                (offset, volume.density_texture.as_ref().map(Handle::id))
            })
            .collect();

        let size = half_size(view.viewport.zw());
        let mut texture = |label: &'static str, format: TextureFormat| {
            texture_cache.get(
                &device,
                TextureDescriptor {
                    label: Some(label),
                    size: Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let (half_depth, air, air_near) = (
            texture("air half depth", HALF_DEPTH_FORMAT),
            texture("air", AIR_FORMAT),
            texture("air near", AIR_FORMAT),
        );
        commands.entity(entity).insert(AirViewResources {
            downsample,
            march,
            march_density,
            composite,
            volumes,
            half_depth,
            air,
            air_near,
        });
    }
}

/// The size of the half-size textures for a drawn picture of `size`: a texel per 2x2 block, the last row or column
/// a block cut short when the size is odd.
fn half_size(size: UVec2) -> UVec2 {
    ((size + UVec2::ONE) / 2).max(UVec2::ONE)
}

#[allow(clippy::too_many_arguments, reason = "a Bevy system: one parameter per thing it reads")]
fn draw_air(
    view: ViewQuery<(
        &ExtractedView,
        &ViewTarget,
        &ViewDepthStencilTexture,
        &AirViewResources,
        &MeshViewBindGroup,
        &Msaa,
    )>,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<AirPipeline>,
    uniforms: Res<AirUniforms>,
    images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (view, target, depth, resources, view_bind_group, msaa) = view.into_inner();
    let (Some(downsample), Some(composite), Some(uniform), Some(depth)) = (
        pipeline_cache.get_render_pipeline(resources.downsample),
        pipeline_cache.get_render_pipeline(resources.composite),
        uniforms.binding(),
        depth.attachment.depth_stencil_views().depth_only_view(),
    ) else {
        return;
    };
    let multisampled = usize::from(!matches!(*msaa, Msaa::Off));
    let layout = |descriptor: &BindGroupLayoutDescriptor| pipeline_cache.get_bind_group_layout(descriptor);
    let device = ctx.render_device().clone();
    let downsample_group = device.create_bind_group(
        "air downsample",
        &layout(&pipeline.downsample_layouts[multisampled]),
        &BindGroupEntries::single(depth),
    );
    let composite_group = device.create_bind_group(
        "air composite",
        &layout(&pipeline.composite_layouts[multisampled]),
        &BindGroupEntries::sequential((
            depth,
            &resources.half_depth.default_view,
            &resources.air.default_view,
            &resources.air_near.default_view,
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "volumetric_lighting");
    let encoder = ctx.command_encoder();
    encoder.push_debug_group("volumetric_lighting");

    let attachment = |view, load| {
        [Some(RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations { load, store: StoreOp::Store },
        })]
    };
    let clear = LoadOp::Clear(LinearRgba::NONE.into());

    {
        let mut render_pass = encoder.begin_render_pass(&pass(
            "air downsample pass",
            &attachment(&resources.half_depth.default_view, clear),
        ));
        render_pass.set_pipeline(downsample);
        render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
        render_pass.set_bind_group(1, &downsample_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    {
        let marched = [&resources.air, &resources.air_near].map(|texture| {
            Some(RenderPassColorAttachment {
                view: &texture.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: clear, store: StoreOp::Store },
            })
        });
        let mut render_pass = encoder.begin_render_pass(&pass("air march pass", &marched));
        render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
        for (offset, density) in &resources.volumes {
            let density = density.and_then(|density| images.get(density));
            let pipeline_id = if density.is_some() { resources.march_density } else { resources.march };
            let Some(march) = pipeline_cache.get_render_pipeline(pipeline_id) else {
                continue;
            };
            let mut entries = DynamicBindGroupEntries::sequential((
                uniform.clone(),
                BindingResource::TextureView(&resources.half_depth.default_view),
            ));
            if let Some(density) = density {
                entries = entries.extend_sequential((
                    BindingResource::TextureView(&density.texture_view),
                    BindingResource::Sampler(&density.sampler),
                ));
            }
            let group = device.create_bind_group(
                "air march",
                &layout(&pipeline.march_layouts[usize::from(density.is_some())]),
                &entries,
            );
            render_pass.set_pipeline(march);
            render_pass.set_bind_group(1, &group, &[*offset]);
            render_pass.draw(0..3, 0..1);
        }
    }

    {
        let mut render_pass = encoder
            .begin_render_pass(&pass("air composite pass", &attachment(target.main_texture_view(), LoadOp::Load)));
        let viewport = view.viewport.as_vec4();
        render_pass.set_viewport(viewport.x, viewport.y, viewport.z, viewport.w, 0.0, 1.0);
        render_pass.set_pipeline(composite);
        render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
        render_pass.set_bind_group(1, &composite_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    encoder.pop_debug_group();
    time_span.end(ctx.command_encoder());
}

/// A render pass that draws to `color_attachments` alone.
fn pass<'a>(
    label: &'a str,
    color_attachments: &'a [Option<RenderPassColorAttachment<'a>>],
) -> RenderPassDescriptor<'a> {
    RenderPassDescriptor {
        label: Some(label),
        color_attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texel_of_the_half_size_air_stands_for_each_2x2_block_of_the_picture() {
        assert_eq!(half_size(UVec2::new(2560, 1440)), UVec2::new(1280, 720));
        // An odd size has a last block cut short, and still a texel for it.
        assert_eq!(half_size(UVec2::new(1281, 721)), UVec2::new(641, 361));
        assert_eq!(half_size(UVec2::ZERO), UVec2::ONE);
    }
}
