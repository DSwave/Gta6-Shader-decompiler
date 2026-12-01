use ash::{Entry, Instance, vk};
use std::ffi::CStr;
use std::io::Cursor;
use std::time::Instant;

use super::*;

pub(crate) fn run_fixture(adapter: Option<usize>) -> Result<HardwareReport, String> {
    let artifact = compile_fixture(BinaryTarget::Spirv)?;
    // The only executable input is the built-in shader with bounded memory accesses.
    unsafe { dispatch(artifact, adapter) }
}

struct Session<'a> {
    instance: &'a Instance,
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    layout: vk::DescriptorSetLayout,
    descriptors: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipeline: vk::Pipeline,
    commands: vk::CommandPool,
    fence: vk::Fence,
    timestamps: vk::QueryPool,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // Calls that submit work must establish completion before this destructor runs.
        unsafe {
            self.device.destroy_query_pool(self.timestamps, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.commands, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_shader_module(self.shader, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_descriptor_pool(self.descriptors, None);
            self.device.destroy_descriptor_set_layout(self.layout, None);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

unsafe fn dispatch(
    artifact: ShaderArtifact,
    adapter: Option<usize>,
) -> Result<HardwareReport, String> {
    let code = ash::util::read_spv(&mut Cursor::new(&artifact.binary))
        .map_err(|error| error.to_string())?;
    unsafe {
        let entry = Entry::load().map_err(|error| error.to_string())?;
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(
                    &vk::ApplicationInfo::default()
                        .application_name(c"ShaderLab")
                        .api_version(vk::API_VERSION_1_1),
                ),
                None,
            )
            .map_err(vk_error)?;
        let setup = select_device(&instance, adapter);
        let (index, physical, queue, timestamp_bits, properties, device) = match setup {
            Ok(selected) => selected,
            Err(error) => {
                instance.destroy_instance(None);
                return Err(error);
            }
        };
        let mut session = Session {
            instance: &instance,
            device,
            buffer: Default::default(),
            memory: Default::default(),
            layout: Default::default(),
            descriptors: Default::default(),
            pipeline_layout: Default::default(),
            shader: Default::default(),
            pipeline: Default::default(),
            commands: Default::default(),
            fence: Default::default(),
            timestamps: Default::default(),
        };
        let device = &session.device;
        let memory_properties = instance.get_physical_device_memory_properties(physical);
        session.buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(BYTES)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(vk_error)?;
        let requirements = device.get_buffer_memory_requirements(session.buffer);
        if requirements.size > 4 * 1024 * 1024 {
            return Err("Vulkan fixture allocation exceeds 4 MiB".into());
        }
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let memory_index = (0..memory_properties.memory_type_count)
            .find(|&i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory_properties.memory_types[i as usize]
                        .property_flags
                        .contains(coherent)
            })
            .ok_or("adapter has no compatible host-visible coherent storage buffer memory")?;
        session.memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_index),
                None,
            )
            .map_err(vk_error)?;
        device
            .bind_buffer_memory(session.buffer, session.memory, 0)
            .map_err(vk_error)?;
        let inputs = fixture_inputs();
        let mapped = device
            .map_memory(session.memory, 0, BYTES, vk::MemoryMapFlags::empty())
            .map_err(vk_error)?;
        std::ptr::copy_nonoverlapping(inputs.as_ptr().cast::<u8>(), mapped.cast(), BYTES as usize);
        device.unmap_memory(session.memory);

        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(storage)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        session.layout = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
            .map_err(vk_error)?;
        let layouts = [session.layout];
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(storage)
            .descriptor_count(1)];
        session.descriptors = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(vk_error)?;
        let sets = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(session.descriptors)
                    .set_layouts(&layouts),
            )
            .map_err(vk_error)?;
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(session.buffer)
            .range(BYTES)];
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(0)
                .descriptor_type(storage)
                .buffer_info(&info)],
            &[],
        );
        session.pipeline_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
            .map_err(vk_error)?;
        session.shader = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .map_err(vk_error)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(session.shader)
            .name(c"CSMain");
        session.pipeline = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(session.pipeline_layout)],
                None,
            )
            .map_err(|(pipelines, error)| {
                for pipeline in pipelines {
                    device.destroy_pipeline(pipeline, None);
                }
                vk_error(error)
            })?[0];

        session.commands = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue),
                None,
            )
            .map_err(vk_error)?;
        let commands = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(session.commands)
                    .command_buffer_count(1),
            )
            .map_err(vk_error)?;
        let cmd = commands[0];
        let timestamped = timestamp_bits > 0;
        if timestamped {
            session.timestamps = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
                .map_err(vk_error)?;
        }
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(vk_error)?;
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, session.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            session.pipeline_layout,
            0,
            &sets,
            &[],
        );
        if timestamped {
            device.cmd_reset_query_pool(cmd, session.timestamps, 0, 2);
            device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                session.timestamps,
                0,
            );
        }
        device.cmd_dispatch(cmd, 2, 1, 1);
        if timestamped {
            device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                session.timestamps,
                1,
            );
        }
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        device.end_command_buffer(cmd).map_err(vk_error)?;
        session.fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(vk_error)?;
        let started = Instant::now();
        device
            .queue_submit(
                device.get_device_queue(queue, 0),
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                session.fence,
            )
            .map_err(vk_error)?;
        if let Err(error) = device.wait_for_fences(&[session.fence], true, 5_000_000_000) {
            // The CLI is the containment boundary. Exit without destroying pending objects
            // if the driver cannot establish completion.
            eprintln!("error: {}", vk_error(error));
            std::process::exit(4);
        }
        let cpu_submit_wait_us = started.elapsed().as_micros();
        let gpu_timestamp_ns = if timestamped {
            let mut ticks = [0u64; 2];
            device
                .get_query_pool_results(
                    session.timestamps,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
                .map_err(vk_error)?;
            let mask = u64::MAX >> (64 - timestamp_bits);
            Some(
                (ticks[1].wrapping_sub(ticks[0]) & mask) as f64
                    * f64::from(properties.limits.timestamp_period),
            )
        } else {
            None
        };
        let mapped = device
            .map_memory(session.memory, 0, BYTES, vk::MemoryMapFlags::empty())
            .map_err(vk_error)?;
        let mut actual = [0u32; WORDS];
        std::ptr::copy_nonoverlapping(
            mapped.cast::<u8>(),
            actual.as_mut_ptr().cast(),
            BYTES as usize,
        );
        device.unmap_memory(session.memory);
        Ok(HardwareReport {
            backend: "vulkan",
            adapter_index: index,
            adapter: CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned(),
            artifact_sha256: artifact.sha256,
            artifact_validation: artifact.validation,
            compiler_version: artifact.compiler_version,
            dispatch_groups: [2, 1, 1],
            workgroup_size: [32, 1, 1],
            cpu_submit_wait_us,
            gpu_timestamp_ns,
            compared_words: WORDS,
            interpreter_status: compare_interpreter(actual)?,
            mismatches: compare(actual),
        })
    }
}

type Selected = (
    usize,
    vk::PhysicalDevice,
    u32,
    u32,
    vk::PhysicalDeviceProperties,
    ash::Device,
);

unsafe fn select_device(instance: &Instance, adapter: Option<usize>) -> Result<Selected, String> {
    unsafe {
        let devices = instance.enumerate_physical_devices().map_err(vk_error)?;
        for (index, physical) in devices.into_iter().enumerate() {
            if adapter.is_some_and(|requested| requested != index) {
                continue;
            }
            let properties = instance.get_physical_device_properties(physical);
            if properties.api_version < vk::API_VERSION_1_1
                || !matches!(
                    properties.device_type,
                    vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
                )
            {
                continue;
            }
            let queues = instance.get_physical_device_queue_family_properties(physical);
            let Some((queue, family)) = queues.iter().enumerate().find(|(_, q)| {
                q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let queue = queue as u32;
            let info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue)
                .queue_priorities(&[1.0])];
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&info),
                    None,
                )
                .map_err(vk_error)?;
            return Ok((
                index,
                physical,
                queue,
                family.timestamp_valid_bits,
                properties,
                device,
            ));
        }
        Err("no matching physical Vulkan 1.1 GPU with a compute queue".into())
    }
}

fn vk_error(error: vk::Result) -> String {
    format!("Vulkan hardware fixture failed: {error:?}")
}
