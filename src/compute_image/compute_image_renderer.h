#pragma once

#include <string>
#include <vector>

#include "gpu_resources.h"
#include "rt_cpu_types.h"

struct ComputeImageRenderer {
  vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
  vk::raii::PipelineLayout computePipelineLayout = nullptr;
  vk::raii::Pipeline computePipeline = nullptr;

  std::vector<vk::raii::DescriptorSet> descriptorSets;
  std::vector<vk::Buffer> pixelBuffers;
  vk::DeviceSize pixelBufferSize = 0;
  std::vector<vk::Buffer> accBuffers;
  vk::DeviceSize accBufferSize = 0;
  std::vector<vk::Buffer> hittableBuffers;
  std::vector<Hittable> hittablesData;
  vk::DeviceSize hittableBufferSize = 0;
  std::vector<vk::Buffer> lightIndexBuffers;
  std::vector<uint32_t> lightIndicesData;
  vk::DeviceSize lightIndexBufferSize = 0;
  std::vector<vk::Buffer> materialBuffers;
  std::vector<Material> materialsData;
  vk::DeviceSize materialBufferSize = 0;
  std::vector<vk::Buffer> textureBuffers;
  std::vector<Texture> texturesData;
  vk::DeviceSize textureBufferSize = 0;
  std::vector<vk::Buffer> perlinBuffers;
  std::vector<Perlin> perlinsData;
  vk::DeviceSize perlinBufferSize = 0;
  std::vector<std::string> imageTexturePaths;
  std::vector<vk::Image> imageTextureImages;
  std::vector<vk::raii::ImageView> imageTextureImageViews;
  vk::raii::Sampler imageTextureSampler = nullptr;
  CameraSettings cameraSettings;
  vk::Extent2D renderExtent{};

  void createDescriptorSetLayout(vk::raii::Device const& device);
  void createComputePipeline(vk::raii::Device const& device);
  void populateWorld();
  void createBuffers(GpuResources& gpuResources, vk::Extent2D const& extent);
  void createImageTextures(GpuResources& gpuResources);
  void createDescriptorSets(
    vk::raii::Device const& device, vk::raii::DescriptorPool const& descriptorPool, std::vector<vk::Buffer> const& uniformBuffers
  );

  [[nodiscard]] vk::Buffer pixelBuffer(uint32_t currentFrame) const;
  [[nodiscard]] vk::DeviceSize pixelOutputSize() const;
  void recordComputeDispatch(vk::raii::CommandBuffer& commandBuffer, uint32_t currentFrame);
  void recordCopyToSwapChain(
    vk::raii::CommandBuffer& commandBuffer, uint32_t currentFrame, vk::Extent2D const& swapChainExtent, vk::Image swapChainImage
  );
};
