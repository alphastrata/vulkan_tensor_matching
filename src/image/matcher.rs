use crate::error::{Result, TensorMatchingError};
use crate::image::loader::ImageData;
use crate::vulkan::{device::VulkanDevice, instance::VulkanInstance, memory::VulkanMemoryManager};
use ash::{Device, vk};
use log::info;
use std::ffi::CString;

// The compute shader for normal normalized cross-correlation
static SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/corr.spv"));

/// Result of a single template match
#[derive(Debug, Clone)]
pub struct TemplateMatch {
    pub x: u32,
    pub y: u32,
    pub correlation: f32,
    pub rotation_angle: f32,
    pub confidence: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
    target_width: u32,
    target_height: u32,
    tmpl_width: u32,
    tmpl_height: u32,
}

/// Vulkan NCC Matcher - GPU-accelerated standard template matching (NCC)
pub struct VulkanNCCMatcher {
    device: Device,
    memory_manager: VulkanMemoryManager,
    compute_queue: vk::Queue,
    compute_command_pool: vk::CommandPool,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    _vulkan_device: VulkanDevice,
    _vulkan_instance: VulkanInstance,
}

impl VulkanNCCMatcher {
    /// Create a new matcher.
    pub fn new() -> Result<Self> {
        info!("Initialising Vulkan NCC Matcher...");

        let vulkan_instance = VulkanInstance::new(false)?;
        let vulkan_device = VulkanDevice::new(&vulkan_instance.instance)?;

        let memory_manager = VulkanMemoryManager::new(
            &vulkan_instance.instance,
            vulkan_device.device.clone(),
            vulkan_device.physical_device,
        )?;

        let device = vulkan_device.device.clone();
        let compute_queue = vulkan_device.compute_queue;

        let compute_command_pool = Self::create_command_pool(&vulkan_device)?;

        let descriptor_set_layout = Self::create_descriptor_set_layout(&vulkan_device.device)?;

        let descriptor_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&descriptor_pool_sizes);
        let descriptor_pool = unsafe {
            vulkan_device
                .device
                .create_descriptor_pool(&descriptor_pool_info, None)?
        };

        let set_layouts = [descriptor_set_layout];
        let descriptor_set_allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        let descriptor_sets = unsafe {
            vulkan_device
                .device
                .allocate_descriptor_sets(&descriptor_set_allocate_info)?
        };
        let descriptor_set = descriptor_sets[0];

        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        };

        let push_constant_ranges = [push_constant_range];
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo {
            set_layout_count: set_layouts.len() as u32,
            p_set_layouts: set_layouts.as_ptr(),
            push_constant_range_count: push_constant_ranges.len() as u32,
            p_push_constant_ranges: push_constant_ranges.as_ptr(),
            ..vk::PipelineLayoutCreateInfo::default()
        };
        let pipeline_layout = unsafe {
            vulkan_device
                .device
                .create_pipeline_layout(&pipeline_layout_info, None)?
        };

        let shader_bytes = SHADER_SPV;
        let mut shader_code = Vec::with_capacity(shader_bytes.len() / 4);
        for chunk in shader_bytes.chunks_exact(4) {
            shader_code.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let shader_module_info = vk::ShaderModuleCreateInfo::default().code(&shader_code);
        let shader_module = unsafe {
            vulkan_device
                .device
                .create_shader_module(&shader_module_info, None)?
        };
        let shader_entry_point = CString::new("main").unwrap();
        let shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(shader_entry_point.as_c_str());
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(shader_stage_info)
            .layout(pipeline_layout);
        let pipelines = unsafe {
            vulkan_device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                .map_err(TensorMatchingError::PipelineCreationError)?
        };
        let pipeline = pipelines[0];
        unsafe {
            vulkan_device
                .device
                .destroy_shader_module(shader_module, None);
        }

        Ok(Self {
            device,
            memory_manager,
            compute_queue,
            compute_command_pool,
            descriptor_set,
            descriptor_pool,
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
            _vulkan_device: vulkan_device,
            _vulkan_instance: vulkan_instance,
        })
    }

    pub fn match_template(
        &self,
        target_image: &ImageData,
        template_image: &ImageData,
        correlation_threshold: f32,
        max_matches: usize,
    ) -> Result<Vec<TemplateMatch>> {
        let out_width = target_image.width - template_image.width + 1;
        let out_height = target_image.height - template_image.height + 1;
        let out_size = (out_width as u64 * out_height as u64 * std::mem::size_of::<f32>() as u64) as vk::DeviceSize;

        if out_width == 0 || out_height == 0 {
            return Err(TensorMatchingError::VulkanError(ash::vk::Result::ERROR_INITIALIZATION_FAILED));
        }

        let target_buffer = self.memory_manager.create_image_buffer(target_image.width, target_image.height, 1)?;
        let template_buffer = self.memory_manager.create_image_buffer(template_image.width, template_image.height, 1)?;
        let result_buffer = self.memory_manager.create_tensor_buffer(out_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, gpu_allocator::MemoryLocation::GpuOnly, "Result Buffer")?;
        let staging_buffer = self.memory_manager.create_tensor_buffer(out_size, vk::BufferUsageFlags::TRANSFER_DST, gpu_allocator::MemoryLocation::CpuToGpu, "Staging Buffer")?;
        
        // Create staging buffers for input data
        let target_staging = self.memory_manager.create_tensor_buffer(
            (target_image.width * target_image.height) as u64 * std::mem::size_of::<f32>() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Target Staging",
        )?;
        let template_staging = self.memory_manager.create_tensor_buffer(
            (template_image.width * template_image.height) as u64 * std::mem::size_of::<f32>() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Template Staging",
        )?;

        // Upload to staging buffers
        self.memory_manager.upload_data(&target_staging, &target_image.data)?;
        self.memory_manager.upload_data(&template_staging, &template_image.data)?;

        let target_info = [vk::DescriptorBufferInfo::default().buffer(target_buffer.buffer).offset(0).range(vk::WHOLE_SIZE)];
        let template_info = [vk::DescriptorBufferInfo::default().buffer(template_buffer.buffer).offset(0).range(vk::WHOLE_SIZE)];
        let result_info = [vk::DescriptorBufferInfo::default().buffer(result_buffer.buffer).offset(0).range(vk::WHOLE_SIZE)];
        
        let descriptor_writes = [
            vk::WriteDescriptorSet::default().dst_set(self.descriptor_set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&target_info),
            vk::WriteDescriptorSet::default().dst_set(self.descriptor_set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&template_info),
            vk::WriteDescriptorSet::default().dst_set(self.descriptor_set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&result_info),
        ];
        unsafe { self.device.update_descriptor_sets(&descriptor_writes, &[]); }

        let cmd_buffer_allocate_info = vk::CommandBufferAllocateInfo::default().command_pool(self.compute_command_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd_buffers = unsafe { self.device.allocate_command_buffers(&cmd_buffer_allocate_info)? };
        let cmd_buffer = cmd_buffers[0];

        let pc = PushConstants { target_width: target_image.width, target_height: target_image.height, tmpl_width: template_image.width, tmpl_height: template_image.height };

        unsafe {
            let cmd_begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cmd_buffer, &cmd_begin_info)?;

            // Copy target data from staging to GPU buffer
            let target_copy = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size((target_image.width * target_image.height) as u64 * std::mem::size_of::<f32>() as u64);
            self.device.cmd_copy_buffer(cmd_buffer, target_staging.buffer, target_buffer.buffer, &[target_copy]);

            // Copy template data from staging to GPU buffer
            let template_copy = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size((template_image.width * template_image.height) as u64 * std::mem::size_of::<f32>() as u64);
            self.device.cmd_copy_buffer(cmd_buffer, template_staging.buffer, template_buffer.buffer, &[template_copy]);

            // Memory barrier to ensure GPU sees copied data
            let memory_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.device.cmd_pipeline_barrier(
                cmd_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[memory_barrier],
                &[],
                &[],
            );

            self.device.cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(cmd_buffer, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, &[self.descriptor_set], &[]);
            self.device.cmd_push_constants(cmd_buffer, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pc));
            self.device.cmd_dispatch(cmd_buffer, out_width.div_ceil(16), out_height.div_ceil(16), 1);

            // Memory barrier to ensure results are visible for transfer
            let memory_barrier2 = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            self.device.cmd_pipeline_barrier(
                cmd_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[memory_barrier2],
                &[],
                &[],
            );

            // Copy result to staging buffer
            let copy_region = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(out_size);
            self.device.cmd_copy_buffer(cmd_buffer, result_buffer.buffer, staging_buffer.buffer, &[copy_region]);

            // Memory barrier to ensure staging buffer is ready for host read
            let memory_barrier3 = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            self.device.cmd_pipeline_barrier(
                cmd_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[memory_barrier3],
                &[],
                &[],
            );

            self.device.end_command_buffer(cmd_buffer)?;
        }

        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let command_buffers = [cmd_buffer];
        let submit_info = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        unsafe {
            self.device.queue_submit(self.compute_queue, &submit_info, fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.destroy_fence(fence, None);
        }

        let mut correlations: Vec<f32> = vec![0.0; (out_width * out_height) as usize];
        self.memory_manager.device_to_host(&staging_buffer, &mut correlations)?;

        self.memory_manager.destroy_buffer(target_buffer)?;
        self.memory_manager.destroy_buffer(template_buffer)?;
        self.memory_manager.destroy_buffer(result_buffer)?;
        self.memory_manager.destroy_buffer(staging_buffer)?;
        self.memory_manager.destroy_buffer(target_staging)?;
        self.memory_manager.destroy_buffer(template_staging)?;

        unsafe { self.device.free_command_buffers(self.compute_command_pool, &[cmd_buffer]); }

        let mut matches: Vec<(u32, u32, f32)> = Vec::new();
        for (idx, &corr) in correlations.iter().enumerate() {
            if corr >= correlation_threshold {
                let y = (idx as u32) / out_width;
                let x = (idx as u32) % out_width;
                matches.push((x + template_image.width / 2, y + template_image.height / 2, corr));
            }
        }

        matches.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        matches.truncate(max_matches);

        Ok(matches.into_iter().map(|(x, y, corr)| TemplateMatch { x, y, correlation: corr, rotation_angle: 0.0, confidence: corr }).collect())
    }

    fn create_command_pool(vulkan_device: &VulkanDevice) -> Result<vk::CommandPool> {
        let create_info = vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(vulkan_device.compute_queue_family_index);
        unsafe { vulkan_device.device.create_command_pool(&create_info, None).map_err(TensorMatchingError::VulkanError) }
    }

    fn create_descriptor_set_layout(device: &Device) -> Result<vk::DescriptorSetLayout> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let create_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        unsafe { device.create_descriptor_set_layout(&create_info, None).map_err(TensorMatchingError::VulkanError) }
    }
}

impl Drop for VulkanNCCMatcher {
    fn drop(&mut self) {
        unsafe {
            // Wait for all GPU work to complete
            let _ = self.device.device_wait_idle();

            // Free descriptor set before destroying its pool (Vulkan requirement)
            let _ = self.device.free_descriptor_sets(self.descriptor_pool, &[self.descriptor_set]);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_command_pool(self.compute_command_pool, None);

            // memory_manager, device, _vulkan_device, and _vulkan_instance
            // are dropped automatically after this Drop completes.
        }
    }
}
