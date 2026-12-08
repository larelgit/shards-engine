//! How the renderer of a game built with NVIDIA DLSS starts (the engine's `dlss` feature): one build for every
//! player has to start on every machine, and DLSS is on few of them.
//!
//! Bevy's DLSS start-up (its `raw_vulkan_init` and `DlssInitPlugin`) makes the renderer a Vulkan one wherever a
//! Vulkan instance comes up, whatever `WgpuSettings::backends` says, and asks NVIDIA's library, linked into the
//! program, what DLSS needs of that instance before any adapter is chosen. Left to itself, on a machine whose Vulkan
//! has no card for the game (a driver without Vulkan, a virtual machine's software renderer, `WGPU_BACKEND=dx12`)
//! it stops with "Unable to find a GPU", though the same game built without DLSS draws there with DirectX 12; and
//! it runs NVIDIA's library on a machine with no NVIDIA card in it. So before Bevy starts its renderer a game with
//! DLSS asks what a game without it asks, every backend the settings name with the same preferences, and takes
//! one of three roads ([`start`], which [`GpuStart`] takes):
//!
//! * **A Vulkan adapter, and an NVIDIA card among Vulkan's**: nothing changes. Bevy starts as it does, and DLSS is
//!   there where the card and its driver have it.
//! * **A Vulkan adapter, and no NVIDIA card**: Bevy starts its Vulkan renderer without its DLSS start-up
//!   (`DlssInitPlugin` left out), which is then the Vulkan renderer of a game built without DLSS: NVIDIA's library
//!   is never called. `display.dlss` says `unsupported`.
//! * **Any other adapter**: the engine hands Bevy that adapter's renderer ready-made (`RenderCreation::Manual`), and
//!   the game draws as one built without DLSS does (`unsupported`).
//!
//! With no adapter at all among the backends asked for, the game stops with Bevy's words for it, as the game without
//! DLSS does: left to Bevy's DLSS start-up it would draw with Vulkan where one was there, though `WGPU_BACKEND`
//! named another backend. So a game with DLSS starts wherever the game without it does, on the adapter that one
//! would have taken, and nowhere else.
//!
//! **When.** At the render plugin's turn, and not as the engine's plugin group is put together: nothing of the
//! graphics card is touched before the plugins before it are built. The log is there by then, and so is Steam in a
//! game played on it (`shards_steam::SteamClientPlugin`), whose overlay hooks the graphics device as it is made. So
//! in a game with DLSS that draws, the group's own `RenderPlugin` and `DlssInitPlugin` are left out, and
//! [`GpuStart`], in the render plugin's place, adds them when it knows the road. A game that sets or disables
//! either of the two on the engine's group changes nothing in such a build.
//!
//! **Copied from Bevy 0.20** (`bevy_render::renderer::initialize_renderer` and `find_adapter_by_name`, and the
//! instance flags of `WgpuSettings::default` as a build without `raw_vulkan_init` has them): the instance's
//! descriptor, how an adapter is chosen and the device's descriptor. Bevy keeps them private. **Compare them again
//! when the engine moves to another Bevy**, and delete the third road when Bevy's raw Vulkan start-up reads
//! `WgpuSettings::backends` and falls back by itself.
//!
//! What the copy leaves out: Bevy's "compatible with this window's surface", which Bevy itself asks only where the
//! window is there before the renderer. With winit on a desktop it is not (the window is made as the event loop
//! starts, after the plugins are built), so there Bevy's own search is this one.

use bevy::anti_alias::dlss::DlssInitPlugin;
use bevy::prelude::*;
use bevy::render::renderer::raw_vulkan_init::AdditionalVulkanFeatures;
use bevy::render::renderer::{RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue};
use bevy::render::settings::{Backends, InstanceFlags, RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::RenderPlugin;

/// NVIDIA's PCI vendor id, as a graphics adapter reports it.
const NVIDIA: u32 = 0x10DE;

/// The renderer of a game with DLSS that draws, in `RenderPlugin`'s place in the engine's plugin group (which
/// leaves out its own `RenderPlugin` and `DlssInitPlugin`): finds the road as it is built (the module's "When"),
/// and adds Bevy's two plugins as that road has them.
pub(crate) struct GpuStart;

impl Plugin for GpuStart {
    fn build(&self, app: &mut App) {
        let render_creation = match start(&WgpuSettings::default()) {
            Start::NoAdapter => panic!("{NO_ADAPTER}"),
            Start::Bevy => {
                app.add_plugins(DlssInitPlugin);
                RenderCreation::default()
            }
            Start::WithoutNvidia(note) => {
                info!("{note}");
                RenderCreation::default()
            }
            Start::Elsewhere(creation, note) => {
                info!("{note}");
                *creation
            }
        };
        app.add_plugins(RenderPlugin { render_creation, ..default() });
    }
}

/// Bevy's words for a machine without an adapter (its `GPU_NOT_FOUND_ERROR_MESSAGE`).
const NO_ADAPTER: &str = "Unable to find a GPU! Make sure you have installed required drivers!";

/// How the renderer of a game with DLSS starts on this machine (the module's three roads), with what the log says
/// of a road that is not Bevy's own: for a renderer made here the adapter too, as Bevy prints the one it chooses.
pub(crate) enum Start {
    /// No renderer: the backends asked for have no adapter here.
    NoAdapter,
    /// Bevy's own start, with its DLSS start-up.
    Bevy,
    /// Bevy's own Vulkan renderer without its DLSS start-up: Vulkan has no NVIDIA card here.
    WithoutNvidia(String),
    /// A renderer of another backend, made here.
    Elsewhere(Box<RenderCreation>, String),
}

/// Whether Bevy's DLSS start-up has anything to ask on a machine whose Vulkan adapters are of these vendors.
fn has_nvidia(vendors: impl IntoIterator<Item = u32>) -> bool {
    vendors.into_iter().any(|vendor| vendor == NVIDIA)
}

/// Which road the renderer of a game with DLSS takes here. [`Start::Bevy`] also for a game that draws nothing
/// (`backends: None`).
pub(crate) fn start(settings: &WgpuSettings) -> Start {
    let Some(backends) = settings.backends else { return Start::Bevy };
    let instance = wgpu::Instance::new(instance_descriptor(backends, settings));
    let Some(adapter) = bevy::tasks::block_on(adapter(&instance, backends, settings)) else { return Start::NoAdapter };
    let info = adapter.get_info();
    if info.backend == wgpu::Backend::Vulkan {
        // Every Vulkan adapter counts, not the chosen one alone: Bevy chooses its own again, with the window in
        // hand, and DLSS must not be lost to a machine that has an NVIDIA card beside another.
        let vendors = bevy::tasks::block_on(instance.enumerate_adapters(Backends::VULKAN)).into_iter().map(|adapter| adapter.get_info().vendor);
        return if has_nvidia(vendors) {
            Start::Bevy
        } else {
            Start::WithoutNvidia("Vulkan has no NVIDIA card here: NVIDIA DLSS is not asked for".to_owned())
        };
    }
    let (device, queue) = match bevy::tasks::block_on(adapter.request_device(&device_descriptor(&adapter, &info, settings))) {
        Ok(made) => made,
        Err(error) => panic!("the graphics adapter {} ({:?}) gave no device: {error}", info.name, info.backend),
    };
    let note = format!("{info:?}\nThe game's adapter here is not a Vulkan one: it draws with {:?}, and without NVIDIA DLSS", info.backend);
    let creation = RenderCreation::manual(
        RenderDevice::from(device),
        RenderQueue::new(queue),
        RenderAdapterInfo::new(info),
        RenderAdapter::new(adapter),
        RenderInstance::new(instance),
        AdditionalVulkanFeatures::default(),
    );
    Start::Elsewhere(Box::new(creation), note)
}

/// Bevy's instance descriptor, with the flags of a build without `raw_vulkan_init`: that feature takes
/// `VALIDATION_INDIRECT_CALL` off in a release build whatever the backends, and DirectX 12 needs it.
fn instance_descriptor(backends: Backends, settings: &WgpuSettings) -> wgpu::InstanceDescriptor {
    let mut flags = InstanceFlags::default();
    if !cfg!(debug_assertions) && !backends.contains(Backends::DX12) {
        flags.remove(InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    wgpu::InstanceDescriptor {
        backends,
        flags: flags.with_env(),
        memory_budget_thresholds: settings.instance_memory_budget_thresholds,
        display: None,
        backend_options: wgpu::BackendOptions {
            gl: wgpu::GlBackendOptions {
                gles_minor_version: settings.gles3_minor_version,
                fence_behavior: wgpu::GlFenceBehavior::Normal,
                debug_fns: wgpu::GlDebugFns::Auto,
            },
            dx12: wgpu::Dx12BackendOptions {
                shader_compiler: settings.dx12_shader_compiler.clone(),
                presentation_system: wgpu::wgt::Dx12SwapchainKind::from_env().unwrap_or_default(),
                latency_waitable_object: wgpu::wgt::Dx12UseFrameLatencyWaitableObject::from_env().unwrap_or_default(),
                force_shader_model: wgpu::ForceShaderModelToken::default(),
                agility_sdk: None,
            },
            noop: wgpu::NoopBackendOptions { enable: false, ..Default::default() },
        },
    }
}

/// The adapter Bevy would choose: the one `WGPU_ADAPTER_NAME` (or the settings) names, else the best by the
/// settings' power preference; `WGPU_FORCE_FALLBACK_ADAPTER` asks for a software one.
async fn adapter(instance: &wgpu::Instance, backends: Backends, settings: &WgpuSettings) -> Option<wgpu::Adapter> {
    let fallback = std::env::var("WGPU_FORCE_FALLBACK_ADAPTER").map_or(settings.force_fallback_adapter, |v| !(v.is_empty() || v == "0" || v == "false"));
    let named = std::env::var("WGPU_ADAPTER_NAME").as_deref().map_or(settings.adapter_name.clone(), |name| Some(name.to_lowercase()));
    if let Some(name) = named {
        for adapter in instance.enumerate_adapters(backends).await {
            if adapter.get_info().name.to_lowercase().contains(&name) {
                return Some(adapter);
            }
        }
    }
    let options = wgpu::RequestAdapterOptions {
        power_preference: settings.power_preference,
        compatible_surface: None,
        force_fallback_adapter: fallback,
        apply_limit_buckets: false,
    };
    instance.request_adapter(&options).await.ok()
}

/// Bevy's device descriptor: the adapter's own features and limits under `WgpuSettingsPriority::Functionality`,
/// the settings' otherwise, then what the settings take away and what they add.
fn device_descriptor<'a>(adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo, settings: &'a WgpuSettings) -> wgpu::DeviceDescriptor<'a> {
    let mut features = wgpu::Features::empty();
    let mut limits = settings.limits.clone();
    if matches!(settings.priority, WgpuSettingsPriority::Functionality) {
        features = adapter.features();
        if info.device_type == wgpu::DeviceType::DiscreteGpu {
            // As Bevy: mapping primary buffers costs a discrete card a trip across the bus.
            features.remove(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        }
        limits = adapter.limits();
    }
    if let Some(disabled) = settings.disabled_features {
        features.remove(disabled);
    }
    features |= settings.features;
    if let Some(constrained) = settings.constrained_limits.as_ref() {
        limits = limits.or_worse_values_from(constrained);
    }
    wgpu::DeviceDescriptor {
        label: settings.device_label.as_ref().map(AsRef::as_ref),
        required_features: features,
        required_limits: limits,
        // SAFETY: as Bevy does for the device it makes itself (bevyengine/bevy#22082); the engine uses no
        // experimental feature of its own.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        memory_hints: settings.memory_hints.clone(),
        trace: wgpu::Trace::Off,
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    // These ask the machine's real graphics adapters, as the engine's other tests of a picture do.

    #[test]
    fn a_game_told_to_draw_without_vulkan_gets_a_renderer_of_another_backend() {
        let settings = WgpuSettings { backends: Some(Backends::DX12), ..default() };
        let Start::Elsewhere(creation, note) = start(&settings) else {
            panic!("DirectX 12 has an adapter on every Windows machine (a software one at the least)");
        };
        let RenderCreation::Manual(resources) = &*creation else { panic!("a renderer made here is handed over ready-made") };
        assert_eq!(resources.2.backend, wgpu::Backend::Dx12);
        assert!(!resources.5.has::<bevy::anti_alias::dlss::DlssSuperResolutionSupported>(), "no DLSS without Vulkan");
        assert!(note.contains("Dx12"), "{note}");
    }

    #[test]
    fn a_game_that_draws_nothing_and_one_that_draws_with_vulkan_are_bevys_to_start() {
        assert!(matches!(start(&WgpuSettings { backends: None, ..default() }), Start::Bevy));
        // Backends without an adapter are no reason to look among others: the game without DLSS stops there.
        assert!(matches!(start(&WgpuSettings { backends: Some(Backends::empty()), ..default() }), Start::NoAdapter));
        // On a machine with a Vulkan card: with Bevy's DLSS start-up where one of Vulkan's cards is NVIDIA's, without
        // it where none is. (Where Vulkan finds no card at all the renderer is made here, and this says nothing.)
        let vulkan = WgpuSettings { backends: Some(Backends::VULKAN), ..default() };
        let instance = wgpu::Instance::new(instance_descriptor(Backends::VULKAN, &vulkan));
        let cards = bevy::tasks::block_on(instance.enumerate_adapters(Backends::VULKAN));
        if !cards.is_empty() {
            let nvidia = has_nvidia(cards.iter().map(|card| card.get_info().vendor));
            match start(&vulkan) {
                Start::Bevy => assert!(nvidia, "DLSS is asked for only where there is an NVIDIA card"),
                Start::WithoutNvidia(note) => assert!(!nvidia && note.contains("no NVIDIA card"), "{note}"),
                Start::Elsewhere(..) => panic!("a Vulkan adapter is Bevy's to start"),
                // The search's own conditions left none of the cards (`WGPU_FORCE_FALLBACK_ADAPTER`, a name).
                Start::NoAdapter => {}
            }
        }
    }

    #[test]
    fn nvidias_library_is_asked_only_where_a_vulkan_card_is_nvidias() {
        assert!(has_nvidia([NVIDIA]));
        assert!(has_nvidia([0x8086, NVIDIA]), "an NVIDIA card beside an integrated one");
        assert!(!has_nvidia([0x1002]) && !has_nvidia([0x8086, 0x1002]), "AMD's, Intel's");
        assert!(!has_nvidia([]));
    }
}
