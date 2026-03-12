// src/image/tensor_matcher.rs

/// Tensorial Template Matching Implementation
/// Based on: "Tensorial template matching for fast cross-correlation with rotations"
/// Martinez-Sanchez et al., arXiv:2408.02398v1 [cs.CV]
use crate::error::Result;
use crate::image::loader::ImageData;
use crate::vulkan::{device::VulkanDevice, instance::VulkanInstance, memory::VulkanMemoryManager};
use ash::{Device, util, vk};
use log::info;
use std::ffi::CString;
use std::sync::Arc;

// Shaders
static TENSORIAL_CORRELATION_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/tensorial_correlation.spv"));
static TENSORIAL_PEAK_DETECTION_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/tensorial_peak_detection.spv"));

#[derive(Debug, Clone)]
pub struct TensorTemplateMatch {
    pub x: u32,
    pub y: u32,
    pub correlation: f32,
    pub rotation_angle: f32,
    pub confidence: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TensorField {
    pub components: [f32; 8],
}

unsafe impl bytemuck::Pod for TensorField {}
unsafe impl bytemuck::Zeroable for TensorField {}

pub struct VulkanTensorMatcher {
    memory_manager: VulkanMemoryManager,
    compute_queue: vk::Queue,
    compute_command_pool: vk::CommandPool,

    // Correlation pipeline
    correlation_descriptor_pool: vk::DescriptorPool,
    correlation_descriptor_set: vk::DescriptorSet,
    correlation_descriptor_set_layout: vk::DescriptorSetLayout,
    correlation_pipeline_layout: vk::PipelineLayout,
    correlation_pipeline: vk::Pipeline,

    // Peak detection pipeline
    peak_descriptor_pool: vk::DescriptorPool,
    peak_descriptor_set: vk::DescriptorSet,
    peak_descriptor_set_layout: vk::DescriptorSetLayout,
    peak_pipeline_layout: vk::PipelineLayout,
    peak_pipeline: vk::Pipeline,

    _vulkan_device: Arc<VulkanDevice>,
    _vulkan_instance: Arc<VulkanInstance>,
}

impl VulkanTensorMatcher {
    pub fn new() -> Result<Self> {
        info!("Initialising Vulkan Tensor Matcher…");

        let vulkan_instance = VulkanInstance::new(false)?;
        let vulkan_device = VulkanDevice::new(&vulkan_instance.instance)?;

        let memory_manager = VulkanMemoryManager::new(
            &vulkan_instance.instance,
            vulkan_device.device.clone(),
            vulkan_device.physical_device,
        )?;

        let compute_queue = vulkan_device.compute_queue;

        let pool_create_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vulkan_device.compute_queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        let compute_command_pool = unsafe {
            vulkan_device
                .device
                .create_command_pool(&pool_create_info, None)?
        };

        // Stage 1: Correlation
        let correlation_descriptor_set_layout = Self::create_descriptor_set_layout(
            &vulkan_device.device,
            &[
                vk::DescriptorType::STORAGE_BUFFER, // Target image
                vk::DescriptorType::STORAGE_BUFFER, // Template image
                vk::DescriptorType::STORAGE_BUFFER, // Output correlation map
                vk::DescriptorType::STORAGE_BUFFER, // Output rotation map
                vk::DescriptorType::STORAGE_BUFFER, // Output tensor field (unused)
                vk::DescriptorType::UNIFORM_BUFFER, // Params
            ],
        )?;
        let correlation_descriptor_pool = Self::create_descriptor_pool(
            &vulkan_device.device,
            &[
                (vk::DescriptorType::STORAGE_BUFFER, 5),
                (vk::DescriptorType::UNIFORM_BUFFER, 1),
            ],
        )?;
        let correlation_descriptor_set = Self::allocate_descriptor_set(
            &vulkan_device.device,
            correlation_descriptor_pool,
            &[correlation_descriptor_set_layout],
        )?;
        let correlation_pipeline_layout = Self::create_pipeline_layout(
            &vulkan_device.device,
            &[correlation_descriptor_set_layout],
        )?;
        let correlation_pipeline = Self::create_compute_pipeline(
            &vulkan_device.device,
            TENSORIAL_CORRELATION_SPV,
            correlation_pipeline_layout,
        )?;

        // Stage 3: Peak Detection
        let peak_descriptor_set_layout = Self::create_descriptor_set_layout(
            &vulkan_device.device,
            &[
                vk::DescriptorType::STORAGE_BUFFER, // Correlation map
                vk::DescriptorType::STORAGE_BUFFER, // Rotation map
                vk::DescriptorType::STORAGE_BUFFER, // Detection results
                vk::DescriptorType::STORAGE_BUFFER, // Atomic counter
                vk::DescriptorType::UNIFORM_BUFFER, // Params
            ],
        )?;
        let peak_descriptor_pool = Self::create_descriptor_pool(
            &vulkan_device.device,
            &[
                (vk::DescriptorType::STORAGE_BUFFER, 4),
                (vk::DescriptorType::UNIFORM_BUFFER, 1),
            ],
        )?;
        let peak_descriptor_set = Self::allocate_descriptor_set(
            &vulkan_device.device,
            peak_descriptor_pool,
            &[peak_descriptor_set_layout],
        )?;
        let peak_pipeline_layout =
            Self::create_pipeline_layout(&vulkan_device.device, &[peak_descriptor_set_layout])?;
        let peak_pipeline = Self::create_compute_pipeline(
            &vulkan_device.device,
            TENSORIAL_PEAK_DETECTION_SPV,
            peak_pipeline_layout,
        )?;

        Ok(Self {
            memory_manager,
            compute_queue,
            compute_command_pool,
            correlation_descriptor_pool,
            correlation_descriptor_set,
            correlation_descriptor_set_layout,
            correlation_pipeline_layout,
            correlation_pipeline,
            peak_descriptor_pool,
            peak_descriptor_set,
            peak_descriptor_set_layout,
            peak_pipeline_layout,
            peak_pipeline,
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
    ) -> Result<Vec<TensorTemplateMatch>> {
        // Step 1: Prepare template buffer
        let template_buffer = self.memory_manager.create_tensor_buffer(
            (template_image.width * template_image.height * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Template",
        )?;
        self.memory_manager
            .upload_data(&template_buffer, &template_image.data)?;

        // Step 2: Compute rotation-invariant correlation
        let (correlation_buffer, rotation_buffer, tensor_field_buffer) = self
            .compute_tensorial_correlation(target_image, &template_buffer, template_image)?;

        // Step 3: Peak detection
        let matches = self.detect_peaks(
            &correlation_buffer,
            &rotation_buffer,
            target_image,
            template_image,
            correlation_threshold,
            max_matches,
        )?;

        // Cleanup
        self.memory_manager.destroy_buffer(template_buffer)?;
        self.memory_manager.destroy_buffer(correlation_buffer)?;
        self.memory_manager.destroy_buffer(rotation_buffer)?;
        self.memory_manager.destroy_buffer(tensor_field_buffer)?;

        Ok(matches)
    }

    fn compute_tensorial_correlation(
        &self,
        target: &ImageData,
        template_tensors: &crate::vulkan::memory::VulkanBuffer,
        template: &ImageData,
    ) -> Result<(
        crate::vulkan::memory::VulkanBuffer,
        crate::vulkan::memory::VulkanBuffer,
        crate::vulkan::memory::VulkanBuffer,
    )> {
        let out_w = target.width - template.width + 1;
        let out_h = target.height - template.height + 1;

        let correlation_buffer = self.memory_manager.create_tensor_buffer(
            (out_w * out_h * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Corr Map",
        )?;
        let rotation_buffer = self.memory_manager.create_tensor_buffer(
            (out_w * out_h * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Rot Map",
        )?;
        let field_buffer = self.memory_manager.create_tensor_buffer(
            (out_w * out_h * 8 * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuOnly,
            "Res Field",
        )?;

        let target_buffer =
            self.memory_manager
                .create_image_buffer(target.width, target.height, 1)?;
        self.memory_manager
            .upload_data(&target_buffer, &target.data)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            tw: u32,
            th: u32,
            tmw: u32,
            tmh: u32,
            thr: f32,
            max: u32,
            num_angles: u32,
            padding: u32,
        }
        let params_buffer = self.memory_manager.create_tensor_buffer(
            32,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Corr Params",
        )?;
        self.memory_manager.upload_data(
            &params_buffer,
            &[Params {
                tw: target.width,
                th: target.height,
                tmw: template.width,
                tmh: template.height,
                thr: 0.0,
                max: 0,
                num_angles: 360,
                padding: 0,
            }],
        )?;

        let t_info = [vk::DescriptorBufferInfo::default()
            .buffer(target_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let tm_info = [vk::DescriptorBufferInfo::default()
            .buffer(template_tensors.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let c_info = [vk::DescriptorBufferInfo::default()
            .buffer(correlation_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let r_info = [vk::DescriptorBufferInfo::default()
            .buffer(rotation_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let f_info = [vk::DescriptorBufferInfo::default()
            .buffer(field_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let p_info = [vk::DescriptorBufferInfo::default()
            .buffer(params_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&t_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&tm_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&c_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&r_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&f_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.correlation_descriptor_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&p_info),
        ];
        unsafe {
            self._vulkan_device
                .device
                .update_descriptor_sets(&writes, &[]);
        }

        self.dispatch(
            self.correlation_pipeline,
            self.correlation_pipeline_layout,
            self.correlation_descriptor_set,
            out_w.div_ceil(16),
            out_h.div_ceil(16),
        )?;

        self.memory_manager.destroy_buffer(target_buffer)?;
        self.memory_manager.destroy_buffer(params_buffer)?;
        Ok((correlation_buffer, rotation_buffer, field_buffer))
    }

    fn detect_peaks(
        &self,
        correlation: &crate::vulkan::memory::VulkanBuffer,
        rotation: &crate::vulkan::memory::VulkanBuffer,
        target: &ImageData,
        template: &ImageData,
        threshold: f32,
        max_results: usize,
    ) -> Result<Vec<TensorTemplateMatch>> {
        let out_w = target.width - template.width + 1;
        let out_h = target.height - template.height + 1;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Raw {
            x: u32,
            y: u32,
            corr: u32,
            rot: u32,
            p: [u32; 4],
        }
        let res_buffer = self.memory_manager.create_tensor_buffer(
            (max_results * 32) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Res",
        )?;
        let counter_buffer = self.memory_manager.create_tensor_buffer(
            4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Count",
        )?;
        self.memory_manager.upload_data(&counter_buffer, &[0u32])?;

        // Boundary margin: small margin to avoid edge artifacts
        let boundary_margin = 10u32;
        
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            w: u32,
            h: u32,
            thr: f32,
            max: u32,
            rad: u32,
            boundary_margin: u32,
            p: [u32; 2],
        }
        let params_buffer = self.memory_manager.create_tensor_buffer(
            32,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::CpuToGpu,
            "Peak Params",
        )?;
        self.memory_manager.upload_data(
            &params_buffer,
            &[Params {
                w: out_w,
                h: out_h,
                thr: threshold,
                max: max_results as u32,
                rad: 10,
                boundary_margin,
                p: [0; 2],
            }],
        )?;

        let c_info = [vk::DescriptorBufferInfo::default()
            .buffer(correlation.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let r_info = [vk::DescriptorBufferInfo::default()
            .buffer(rotation.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let res_info = [vk::DescriptorBufferInfo::default()
            .buffer(res_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let count_info = [vk::DescriptorBufferInfo::default()
            .buffer(counter_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let p_info = [vk::DescriptorBufferInfo::default()
            .buffer(params_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.peak_descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&c_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.peak_descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&r_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.peak_descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&res_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.peak_descriptor_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&count_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.peak_descriptor_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&p_info),
        ];
        unsafe {
            self._vulkan_device
                .device
                .update_descriptor_sets(&writes, &[]);
        }

        self.dispatch(
            self.peak_pipeline,
            self.peak_pipeline_layout,
            self.peak_descriptor_set,
            out_w.div_ceil(16),
            out_h.div_ceil(16),
        )?;

        let mut count = [0u32];
        self.memory_manager
            .device_to_host(&counter_buffer, &mut count)?;
        let n = count[0].min(max_results as u32) as usize;
        let mut raws = vec![
            Raw {
                x: 0,
                y: 0,
                corr: 0,
                rot: 0,
                p: [0; 4]
            };
            n
        ];
        self.memory_manager.device_to_host(&res_buffer, &mut raws)?;

        let mut matches: Vec<TensorTemplateMatch> = raws
            .iter()
            .map(|d| TensorTemplateMatch {
                x: d.x + template.width / 2,
                y: d.y + template.height / 2,
                correlation: d.corr as f32 / 10000.0,
                rotation_angle: d.rot as f32 / 10000.0,
                confidence: d.corr as f32 / 10000.0,
            })
            .collect();
        matches.sort_by(|a, b| b.correlation.partial_cmp(&a.correlation).unwrap());

        self.memory_manager.destroy_buffer(res_buffer)?;
        self.memory_manager.destroy_buffer(counter_buffer)?;
        self.memory_manager.destroy_buffer(params_buffer)?;
        Ok(matches)
    }

    fn dispatch(
        &self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        x: u32,
        y: u32,
    ) -> Result<()> {
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.compute_command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe {
            self._vulkan_device
                .device
                .allocate_command_buffers(&allocate_info)?[0]
        };
        unsafe {
            self._vulkan_device.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self._vulkan_device.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline,
            );
            self._vulkan_device.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            );
            self._vulkan_device.device.cmd_dispatch(cmd, x, y, 1);
            self._vulkan_device.device.end_command_buffer(cmd)?;
            let bufs = [cmd];
            self._vulkan_device.device.queue_submit(
                self.compute_queue,
                &[vk::SubmitInfo::default().command_buffers(&bufs)],
                vk::Fence::null(),
            )?;
            self._vulkan_device
                .device
                .queue_wait_idle(self.compute_queue)?;
            self._vulkan_device
                .device
                .free_command_buffers(self.compute_command_pool, &[cmd]);
        }
        Ok(())
    }

    fn create_descriptor_set_layout(
        device: &Device,
        types: &[vk::DescriptorType],
    ) -> Result<vk::DescriptorSetLayout> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = types
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(t)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        unsafe {
            Ok(device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?)
        }
    }

    fn create_descriptor_pool(
        device: &Device,
        sizes: &[(vk::DescriptorType, u32)],
    ) -> Result<vk::DescriptorPool> {
        let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes
            .iter()
            .map(|&(t, c)| vk::DescriptorPoolSize::default().ty(t).descriptor_count(c))
            .collect();
        unsafe {
            Ok(device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?)
        }
    }

    fn allocate_descriptor_set(
        device: &Device,
        pool: vk::DescriptorPool,
        layouts: &[vk::DescriptorSetLayout],
    ) -> Result<vk::DescriptorSet> {
        unsafe {
            Ok(device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(layouts),
            )?[0])
        }
    }

    fn create_pipeline_layout(
        device: &Device,
        layouts: &[vk::DescriptorSetLayout],
    ) -> Result<vk::PipelineLayout> {
        unsafe {
            Ok(device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(layouts),
                None,
            )?)
        }
    }

    fn create_compute_pipeline(
        device: &Device,
        code: &[u8],
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline> {
        let shader = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default()
                    .code(&util::read_spv(&mut std::io::Cursor::new(code))?),
                None,
            )?
        };
        let entry = CString::new("main").unwrap();
        let pipe = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(shader)
                                .name(&entry),
                        )
                        .layout(layout)],
                    None,
                )
                .map_err(|e| e.1)?[0]
        };
        unsafe {
            device.destroy_shader_module(shader, None);
        }
        Ok(pipe)
    }
}

impl Drop for VulkanTensorMatcher {
    fn drop(&mut self) {
        unsafe {
            let d = &self._vulkan_device.device;
            d.destroy_pipeline(self.peak_pipeline, None);
            d.destroy_pipeline_layout(self.peak_pipeline_layout, None);
            d.destroy_descriptor_pool(self.peak_descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.peak_descriptor_set_layout, None);
            d.destroy_pipeline(self.correlation_pipeline, None);
            d.destroy_pipeline_layout(self.correlation_pipeline_layout, None);
            d.destroy_descriptor_pool(self.correlation_descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.correlation_descriptor_set_layout, None);
            d.destroy_command_pool(self.compute_command_pool, None);
        }
    }
}
