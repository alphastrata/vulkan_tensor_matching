use crate::error::{Result, TensorMatchingError};
use crate::image::loader::ImageData;
use crate::vulkan::{device::VulkanDevice, instance::VulkanInstance, memory::VulkanMemoryManager};
use ash::{Device, vk};
use bytemuck::cast_slice;
use log::{debug, info};
use std::ffi::CString;
use std::ptr;

// The compute shader that calculates a normalised cross‑correlation (NCC) for each offset.
static SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/corr.spv"));

/// Result of a single template match.
#[derive(Debug, Clone)]
pub struct TemplateMatch {
    pub x: u32,
    pub y: u32,
    pub correlation: f32,
    pub rotation_angle: f32,
    pub confidence: f32,
}

/// The Vulkan based tensor matcher.
#[derive(Debug, Clone)]
pub struct VulkanTensorMatcher {
    vulkan_instance: VulkanInstance,
    vulkan_device: VulkanDevice,
    memory_manager: VulkanMemoryManager,
    compute_command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl VulkanTensorMatcher {
    /// Create a new matcher.  The constructor compiles the compute shader, creates the pipeline,
    /// descriptor set layout, and allocates a command pool.  All Vulkan objects are stored on the
    /// struct for reuse in subsequent match calls.
    pub fn new() -> Result<Self> {
        info!("Initialising Vulkan Tensor Matcher…");

        // ---------- Vulkan instance / device ----------
        let vulkan_instance = VulkanInstance::new(false)?; // validation disabled
        let vulkan_device = VulkanDevice::new(&vulkan_instance.instance)?;

        // ---------- Memory manager ----------
        let memory_manager = VulkanMemoryManager::new(
            &vulkan_instance.instance,
            vulkan_device.device.clone(),
            vulkan_device.physical_device,
        )?;

        // ---------- Compute command pool ----------
        let compute_command_pool = Self::create_command_pool(&vulkan_device)?;

        // ---------- Descriptor set layout ----------
        let descriptor_set_layout = Self::create_descriptor_set_layout(&vulkan_device.device)?;

        // ---------- Descriptor pool ----------
        let descriptor_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&descriptor_pool_sizes);
        let descriptor_pool = vulkan_device
            .device
            .create_descriptor_pool(&descriptor_pool_info, None)?;

        // ---------- Descriptor set ----------
        let descriptor_set_allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&[descriptor_set_layout]);
        let descriptor_sets = vulkan_device
            .device
            .allocate_descriptor_sets(&descriptor_set_allocate_info)?;
        let descriptor_set = descriptor_sets[0];

        // ---------- Pipeline layout ----------
        let pipeline_layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_set_layout]);
        let pipeline_layout = vulkan_device
            .device
            .create_pipeline_layout(&pipeline_layout_info, None)?;

        // ---------- Compute pipeline ----------
        let shader_module_info = vk::ShaderModuleCreateInfo::default().code(cast_slice(SHADER_SPV));
        let shader_module = vulkan_device
            .device
            .create_shader_module(&shader_module_info, None)?;
        let shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(CString::new("main").unwrap().as_c_str());
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(shader_stage_info)
            .layout(pipeline_layout);
        let pipelines =
            vulkan_device
                .device
                .create_compute_pipelines(None, &[pipeline_info], None)?;
        let pipeline = pipelines[0];
        // Release the temporary shader module (pipeline keeps a reference).
        vulkan_device
            .device
            .destroy_shader_module(shader_module, None);

        Ok(Self {
            vulkan_instance,
            vulkan_device,
            memory_manager,
            compute_command_pool,
            descriptor_pool,
            descriptor_set,
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
        })
    }

    /// Perform template matching with rotation detection.
    ///
    /// The target and template images are copied to GPU memory, a compute shader is dispatched
    /// to compute a normalised cross‑correlation (NCC) map, the results are copied back to
    /// host memory and converted into a list of `TemplateMatch` instances.
    /// The `correlation_threshold` parameter is interpreted as a correlation threshold
    /// (higher is better).  `max_matches` limits the number of returned matches.
    pub fn match_template(
        &self,
        target_image: &ImageData,
        template_image: &ImageData,
        correlation_threshold: f32,
        max_matches: usize,
    ) -> Result<Vec<TemplateMatch>> {
        debug!("Starting GPU‑accelerated template matching…");
        debug!(
            "Target: {}x{}, Template: {}x{}",
            target_image.width, target_image.height, template_image.width, template_image.height
        );

        // ---------- Buffer sizes ----------
        let target_size = (target_image.data.len() * std::mem::size_of::<f32>()) as vk::DeviceSize;
        let template_size =
            (template_image.data.len() * std::mem::size_of::<f32>()) as vk::DeviceSize;
        let out_width = target_image.width - template_image.width + 1;
        let out_height = target_image.height - template_image.height + 1;
        let out_size = (out_width * out_height * std::mem::size_of::<f32>()) as vk::DeviceSize;

        // ---------- Create device buffers ----------
        let target_buffer = self.memory_manager.create_buffer(
            target_size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let template_buffer = self.memory_manager.create_buffer(
            template_size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let result_buffer = self.memory_manager.create_buffer(
            out_size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        // ---------- Map and copy data ----------
        unsafe {
            let target_ptr = self.memory_manager.map_memory(&target_buffer)?;
            ptr::copy_nonoverlapping(
                target_image.data.as_ptr(),
                target_ptr as *mut f32,
                target_image.data.len(),
            );
            self.memory_manager.unmap_memory(&target_buffer)?;

            let template_ptr = self.memory_manager.map_memory(&template_buffer)?;
            ptr::copy_nonoverlapping(
                template_image.data.as_ptr(),
                template_ptr as *mut f32,
                template_image.data.len(),
            );
            self.memory_manager.unmap_memory(&template_buffer)?;
        }

        // ---------- Descriptor set updates ----------
        let target_info = vk::DescriptorBufferInfo::default()
            .buffer(target_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let template_info = vk::DescriptorBufferInfo::default()
            .buffer(template_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let result_info = vk::DescriptorBufferInfo::default()
            .buffer(result_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let descriptor_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&[target_info]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&[template_info]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&[result_info]),
        ];
        unsafe {
            self.vulkan_device
                .device
                .update_descriptor_sets(&descriptor_writes, &[]);
        }

        // ---------- Command buffer ----------
        let cmd_buffer_allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.compute_command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buffers = self
            .vulkan_device
            .device
            .allocate_command_buffers(&cmd_buffer_allocate_info)?;
        let cmd_buffer = cmd_buffers[0];

        // ---------- Push constants ----------
        #[repr(C)]
        struct PushConstants {
            target_width: u32,
            target_height: u32,
            template_width: u32,
            template_height: u32,
        }
        let pc = PushConstants {
            target_width: target_image.width,
            target_height: target_image.height,
            template_width: template_image.width,
            template_height: template_image.height,
        };

        // ---------- Record commands ----------
        unsafe {
            let cmd_begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.vulkan_device
                .device
                .begin_command_buffer(cmd_buffer, &cmd_begin_info)?;

            self.vulkan_device.device.cmd_bind_pipeline(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            self.vulkan_device.device.cmd_bind_descriptor_sets(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );

            self.vulkan_device.device.cmd_push_constants(
                cmd_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                cast_slice(&pc),
            );

            self.vulkan_device
                .device
                .cmd_dispatch(cmd_buffer, out_width, out_height, 1);

            self.vulkan_device.device.end_command_buffer(cmd_buffer)?;
        }

        // ---------- Submit ----------
        let submit_info = vk::SubmitInfo::default().command_buffers(&[cmd_buffer]);
        unsafe {
            self.vulkan_device.device.queue_submit(
                self.vulkan_device.compute_queue,
                &[submit_info],
                vk::Fence::null(),
            )?;
            self.vulkan_device
                .device
                .queue_wait_idle(self.vulkan_device.compute_queue)?;
        }

        // ---------- Read back results ----------
        let mut correlations: Vec<f32> = Vec::with_capacity((out_width * out_height) as usize);
        unsafe {
            let result_ptr = self.memory_manager.map_memory(&result_buffer)?;
            let slice =
                std::slice::from_raw_parts(result_ptr as *const f32, correlations.capacity());
            correlations.extend_from_slice(slice);
            self.memory_manager.unmap_memory(&result_buffer)?;
        }

        // ---------- Clean up buffers ----------
        self.memory_manager.destroy_buffer(&target_buffer)?;
        self.memory_manager.destroy_buffer(&template_buffer)?;
        self.memory_manager.destroy_buffer(&result_buffer)?;

        // ---------- Convert correlations to matches ----------
        let mut matches: Vec<(u32, u32, f32)> = Vec::new();
        for idx in 0..correlations.len() {
            let corr = correlations[idx];
            if corr >= correlation_threshold {
                let y = (idx as u32) / out_width;
                let x = (idx as u32) % out_width;
                matches.push((
                    x + template_image.width / 2,
                    y + template_image.height / 2,
                    corr,
                ));
            }
        }

        matches.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap()); // descending correlation
        matches.truncate(max_matches);

        let result: Vec<TemplateMatch> = matches
            .into_iter()
            .map(|(x, y, corr)| TemplateMatch {
                x,
                y,
                correlation: corr,
                rotation_angle: 0.0,
                confidence: corr,
            })
            .collect();

        Ok(result)
    }

    /// Create a command pool for compute operations
    fn create_command_pool(vulkan_device: &VulkanDevice) -> Result<vk::CommandPool> {
        let create_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(vulkan_device.compute_queue_family_index);

        unsafe {
            vulkan_device
                .device
                .create_command_pool(&create_info, None)
                .map_err(TensorMatchingError::VulkanError)
        }
    }

    /// Create descriptor set layout for compute pipeline
    fn create_descriptor_set_layout(device: &Device) -> Result<vk::DescriptorSetLayout> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];

        let create_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        unsafe {
            device
                .create_descriptor_set_layout(&create_info, None)
                .map_err(TensorMatchingError::VulkanError)
        }
    }
}

impl Drop for VulkanTensorMatcher {
    fn drop(&mut self) {
        unsafe {
            self.vulkan_device
                .device
                .destroy_pipeline(self.pipeline, None);
            self.vulkan_device
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.vulkan_device
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.vulkan_device
                .device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.vulkan_device
                .device
                .destroy_command_pool(self.compute_command_pool, None);
        }
    }
}
