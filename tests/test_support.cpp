#include "test_support.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace test
{
    namespace
    {
        int failures = 0;

        bool hasExtension(VkPhysicalDevice gpu, const char* name)
        {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> props(count);
            vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, props.data());
            for (const VkExtensionProperties& prop : props) {
                if (std::strcmp(prop.extensionName, name) == 0) {
                    return true;
                }
            }
            return false;
        }

        VkPhysicalDevice findGpu(VkInstance instance, uint32_t vendorId)
        {
            uint32_t count = 0;
            vkEnumeratePhysicalDevices(instance, &count, nullptr);
            std::vector<VkPhysicalDevice> gpus(count);
            vkEnumeratePhysicalDevices(instance, &count, gpus.data());
            for (VkPhysicalDevice gpu : gpus) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(gpu, &props);
                if (vendorId == 0 || props.vendorID == vendorId) {
                    return gpu;
                }
            }
            return VK_NULL_HANDLE;
        }

        uint32_t findQueueFamily(VkPhysicalDevice gpu)
        {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
            uint32_t computeOnly = UINT32_MAX;
            for (uint32_t i = 0; i < count; ++i) {
                const VkQueueFlags flags = families[i].queueFlags;
                if ((flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                    (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                    return i;
                }
                if ((flags & VK_QUEUE_COMPUTE_BIT) != 0 && computeOnly == UINT32_MAX) {
                    computeOnly = i;
                }
            }
            return computeOnly;
        }
    }

    bool check(bool condition, const char* what)
    {
        std::printf("[%s] %s\n", condition ? "PASS" : "FAIL", what);
        if (!condition) {
            ++failures;
        }
        return condition;
    }

    int finish()
    {
        std::printf("%s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
        return failures == 0 ? 0 : 1;
    }

    VulkanContext::~VulkanContext()
    {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            vkDestroyCommandPool(device, commandPool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }

    ContextStatus VulkanContext::create(std::span<const char* const> instanceExtensions,
                                        std::span<const char* const> deviceExtensions, uint32_t vendorId)
    {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.apiVersion = VK_API_VERSION_1_4;
        VkInstanceCreateInfo instanceInfo{};
        instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instanceInfo.pApplicationInfo = &appInfo;
        instanceInfo.enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size());
        instanceInfo.ppEnabledExtensionNames = instanceExtensions.data();
        const VkResult instanceResult = vkCreateInstance(&instanceInfo, nullptr, &instance);
        if (instanceResult != VK_SUCCESS) {
            if (instanceResult == VK_ERROR_EXTENSION_NOT_PRESENT || instanceResult == VK_ERROR_LAYER_NOT_PRESENT) {
                check(false, "required Vulkan instance extensions available");
                return ContextStatus::Failed;
            }
            std::printf("[SKIP] no Vulkan instance\n");
            return ContextStatus::Unavailable;
        }

        gpu = findGpu(instance, vendorId);
        if (gpu == VK_NULL_HANDLE) {
            std::printf("[SKIP] no matching GPU\n");
            return ContextStatus::Unavailable;
        }
        bool hasAllExtensions = true;
        for (const char* name : deviceExtensions) {
            hasAllExtensions &= check(hasExtension(gpu, name), name);
        }
        if (!hasAllExtensions) {
            return ContextStatus::Failed;
        }

        VkPhysicalDeviceProperties gpuProps{};
        vkGetPhysicalDeviceProperties(gpu, &gpuProps);
        VkPhysicalDeviceVulkan14Features features14{};
        features14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
        VkPhysicalDeviceVulkan13Features features13{};
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (gpuProps.apiVersion >= VK_API_VERSION_1_4) {
            features13.pNext = &features14;
        }
        VkPhysicalDeviceVulkan12Features features12{};
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features12.pNext = &features13;
        VkPhysicalDeviceVulkan11Features features11{};
        features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        features11.pNext = &features12;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &features11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);

        queueFamily = findQueueFamily(gpu);
        if (!check(queueFamily != UINT32_MAX, "compute-capable queue family found")) {
            return ContextStatus::Failed;
        }
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = queueFamily;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;

        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.pNext = &features;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        deviceInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        deviceInfo.ppEnabledExtensionNames = deviceExtensions.data();
        if (!check(vkCreateDevice(gpu, &deviceInfo, nullptr, &device) == VK_SUCCESS, "Vulkan device created")) {
            device = VK_NULL_HANDLE;
            return ContextStatus::Failed;
        }
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queueFamily;
        if (!check(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) == VK_SUCCESS,
                   "command pool created")) {
            return ContextStatus::Failed;
        }
        return ContextStatus::Ready;
    }

    VkCommandBuffer VulkanContext::beginCommands() const
    {
        VkCommandBufferAllocateInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdInfo.commandPool = commandPool;
        cmdInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device, &cmdInfo, &cmd) == VK_SUCCESS, "command buffer allocated");

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS, "command buffer begun");
        return cmd;
    }

    bool VulkanContext::submit(VkCommandBuffer cmd) const
    {
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            return false;
        }
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmd;
        return vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE) == VK_SUCCESS;
    }

    void VulkanContext::waitIdle() const
    {
        vkQueueWaitIdle(queue);
    }

    HostBuffer createHostBuffer(const VulkanContext& vulkan, VkDeviceSize size)
    {
        HostBuffer result;
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!check(vkCreateBuffer(vulkan.device, &bufferInfo, nullptr, &result.buffer) == VK_SUCCESS,
                   "host buffer created")) {
            return result;
        }

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(vulkan.device, result.buffer, &requirements);
        VkPhysicalDeviceMemoryProperties memoryProps{};
        vkGetPhysicalDeviceMemoryProperties(vulkan.gpu, &memoryProps);
        constexpr VkMemoryPropertyFlags kHostFlags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t memoryType = UINT32_MAX;
        for (uint32_t i = 0; i < memoryProps.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags flags = memoryProps.memoryTypes[i].propertyFlags;
            if ((requirements.memoryTypeBits & (1u << i)) && (flags & kHostFlags) == kHostFlags) {
                memoryType = i;
                if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                    break;
                }
            }
        }
        if (!check(memoryType != UINT32_MAX, "host-visible memory type found")) {
            return result;
        }

        VkMemoryAllocateFlagsInfo flagsInfo{};
        flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.pNext = &flagsInfo;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = memoryType;
        if (!check(vkAllocateMemory(vulkan.device, &allocInfo, nullptr, &result.memory) == VK_SUCCESS,
                   "host buffer memory allocated") ||
            !check(vkBindBufferMemory(vulkan.device, result.buffer, result.memory, 0) == VK_SUCCESS,
                   "host buffer memory bound") ||
            !check(vkMapMemory(vulkan.device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped) == VK_SUCCESS &&
                       result.mapped != nullptr,
                   "host buffer mapped")) {
            return result;
        }
        std::memset(result.mapped, 0, size);

        VkBufferDeviceAddressInfo addressInfo{};
        addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addressInfo.buffer = result.buffer;
        result.address = vkGetBufferDeviceAddress(vulkan.device, &addressInfo);
        return result;
    }

    void destroyHostBuffer(const VulkanContext& vulkan, HostBuffer& buffer)
    {
        vkDestroyBuffer(vulkan.device, buffer.buffer, nullptr);
        vkFreeMemory(vulkan.device, buffer.memory, nullptr);
    }

    static std::vector<uint32_t> readSpirv(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return {};
        }
        const std::streampos endPos = file.tellg();
        if (endPos <= 0 || (static_cast<size_t>(endPos) % sizeof(uint32_t)) != 0) {
            return {};
        }
        std::vector<uint32_t> code(static_cast<size_t>(endPos) / sizeof(uint32_t));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(code.size() * sizeof(uint32_t)))) {
            return {};
        }
        return code;
    }

    VkPipeline createComputePipeline(const VulkanContext& vulkan, VkPipelineLayout layout,
                                     const std::string& spirvPath, const char* entry)
    {
        const std::vector<uint32_t> code = readSpirv(spirvPath);
        if (code.empty()) {
            std::printf("  missing %s\n", spirvPath.c_str());
            return VK_NULL_HANDLE;
        }

        VkShaderModuleCreateInfo moduleInfo{};
        moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        moduleInfo.codeSize = code.size() * sizeof(uint32_t);
        moduleInfo.pCode = code.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vulkan.device, &moduleInfo, nullptr, &module) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = module;
        pipelineInfo.stage.pName = entry;
        pipelineInfo.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult result =
            vkCreateComputePipelines(vulkan.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline);
        vkDestroyShaderModule(vulkan.device, module, nullptr);
        return result == VK_SUCCESS ? pipeline : VK_NULL_HANDLE;
    }
}
