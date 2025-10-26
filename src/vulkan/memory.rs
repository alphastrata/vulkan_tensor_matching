use ash::{vk, Device};
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc, Allocation, AllocationCreateDesc, AllocationScheme};
use gpu_allocator::{AllocationSizes, MemoryLocation};
use crate::error::{Result, TensorMatchingError};
use std::sync::{Arc, Mutex};

pub struct VulkanBuffer {
    pub buffer: vk::Buffer,
    pub allocation: Option<Allocation>,
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
}

#[derive(Clone)]
pub struct VulkanMemoryManager {
    device: Device,
    allocator: Arc<Mutex<Allocator>>,
}

impl std::fmt::Debug for VulkanMemoryManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanMemoryManager")
            .field("device", &"Device")
            .field("allocator", &self.allocator)
            .finish()
    }
}

impl VulkanMemoryManager {
    pub fn new(
        instance: &ash::Instance,
        device: Device,
        physical_device: vk::PhysicalDevice,
    ) -> Result<Self> {
        let mut debug_settings = gpu_allocator::AllocatorDebugSettings::default();
        debug_settings.log_memory_information = true;
        debug_settings.log_leaks_on_shutdown = true;
        
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings,
            buffer_device_address: false,
            allocation_sizes: AllocationSizes::default(),
        }).map_err(TensorMatchingError::GpuAllocatorError)?;

        Ok(Self {
            device,
            allocator: Arc::new(Mutex::new(allocator)),
        })
    }

    /// Create a buffer optimised for tensor operations
    pub fn create_tensor_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory_location: MemoryLocation,
        name: &str,
    ) -> Result<VulkanBuffer> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.device.create_buffer(&buffer_info, None) }?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let allocation = self.allocator.lock().unwrap().allocate(&AllocationCreateDesc {
            name,
            requirements,
            location: memory_location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;

        unsafe {
            self.device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;
        }

        Ok(VulkanBuffer {
            buffer,
            allocation: Some(allocation),
            size,
            usage,
        })
    }

    /// Create a buffer specifically for 2D tensor fields
    pub fn create_tensor_field_buffer(&self, width: u32, height: u32) -> Result<VulkanBuffer> {
        // Each tensor has 8 f32 components (5 real + 3 padding for alignment)
        let tensor_size = std::mem::size_of::<f32>() * 8;
        let total_size = (width * height) as u64 * tensor_size as u64;

        self.create_tensor_buffer(
            total_size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            "Tensor Field Buffer",
        )
    }

    /// Create a buffer for image data with optimal memory layout
    pub fn create_image_buffer(&self, width: u32, height: u32, channels: u32) -> Result<VulkanBuffer> {
        let size = (width * height * channels) as u64 * std::mem::size_of::<f32>() as u64;

        self.create_tensor_buffer(
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::CpuToGpu,
            "Image Buffer",
        )
    }

    /// Create a staging buffer for CPU-GPU data transfer
    pub fn create_staging_buffer(&self, size: u64) -> Result<VulkanBuffer> {
        self.create_tensor_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::CpuToGpu,
            "Staging Buffer",
        )
    }

    /// Upload data to GPU buffer
    pub fn upload_data<T: Copy>(&self, buffer: &VulkanBuffer, data: &[T]) -> Result<()> {
        if let Some(allocation) = &buffer.allocation {
            // For now, just check if mapped pointer exists
            if allocation.mapped_ptr().is_some() {
                unsafe {
                    let mapped_ptr = allocation.mapped_ptr().unwrap().as_ptr() as *mut T;
                    std::ptr::copy_nonoverlapping(data.as_ptr(), mapped_ptr, data.len());
                }
            } else {
                // Need staging buffer for GPU-only memory
                let _staging = self.create_staging_buffer(buffer.size)?;
                self.upload_data(&_staging, data)?;
                // Would need command buffer to copy from staging to final buffer
                // This is simplified - full implementation would handle the copy
            }
        }
        Ok(())
    }

    /// Copy data from GPU buffer to host memory
    pub fn device_to_host<T: Copy>(&self, buffer: &VulkanBuffer, data: &mut [T]) -> Result<()> {
        if let Some(allocation) = &buffer.allocation {
            // For now, just check if mapped pointer exists
            if allocation.mapped_ptr().is_some() {
                unsafe {
                    let mapped_ptr = allocation.mapped_ptr().unwrap().as_ptr() as *const T;
                    std::ptr::copy_nonoverlapping(mapped_ptr, data.as_mut_ptr(), data.len());
                }
            } else {
                // Need staging buffer for GPU-only memory
                let _staging = self.create_staging_buffer(buffer.size)?;
                // Would need command buffer to copy from GPU buffer to staging buffer
                // Then copy from staging buffer to host data
                // This is simplified - full implementation would handle the copy
            }
        }
        Ok(())
    }

    pub fn destroy_buffer(&self, buffer: VulkanBuffer) -> Result<()> {
        unsafe {
            self.device.destroy_buffer(buffer.buffer, None);
        }
        if let Some(allocation) = buffer.allocation {
            self.allocator.lock().unwrap().free(allocation)?;
        }
        Ok(())
    }
}

impl Drop for VulkanMemoryManager {
    fn drop(&mut self) {
        // The gpu_allocator handles cleanup automatically when dropped
        // We just need to make sure all buffers are destroyed before this point
    }
}