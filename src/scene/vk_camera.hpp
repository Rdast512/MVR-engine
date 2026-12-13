#pragma once
#include <array>
#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_device.hpp"
#include "core/vk_swapchain.hpp"

class Camera
{
public:
    explicit Camera(SwapChain& swapChain);
    ~Camera();

    // free-fly movement (camera-local axes)
    void moveForward(float delta); // along forward vector
    void moveRight(float delta); // along right vector
    void moveUp(float delta); // along world-up vector

    void rotate(float yawDelta, float pitchDelta);

    // look at target from a fixed offset
    void focusOn(const glm::vec3& target, float distance = 5.0f);
    void lookAt(const glm::vec3& position, const glm::vec3& target);
    void teleportTo(const glm::vec3& position);

    // allocates the per-frame camera UBOs
    void createBuffers(const Device& device, const VkAllocator& vkAllocator);

    // clamped to [10, 150] degrees
    void setFov(float fovVerticalDegrees);
    void addFov(float deltaDegrees); // for scroll-wheel

    [[nodiscard]] float getFovDegrees() const { return glm::degrees(fov); }

    [[nodiscard]] float getNearPlane() const { return nearPlane; }
    void setNearPlane(float nearZ)
    {
        nearPlane = nearZ;
        projDirty = true;
    }

    [[nodiscard]] float getFarPlane() const { return farPlane; }
    void setFarPlane(float farZ)
    {
        farPlane = farZ;
        projDirty = true;
    }

    // updates unjittered + jittered matrices and temporal history; defaults to native swapchain extent with zero jitter
    void updateCameraData(uint8_t currentImage, vk::Extent2D renderExtent = {}, vk::Extent2D displayExtent = {},
                          bool enableJitter = false, uint32_t jitterFrameIndex = 0);

    // halton(2, 3) subpixel jitter in [-0.5, +0.5] px and phase count = max(8, round(8 * (display/render)^2))
    [[nodiscard]] static uint32_t computeJitterPhaseCount(vk::Extent2D renderExtent,
                                                          vk::Extent2D displayExtent) noexcept;
    [[nodiscard]] static glm::vec2 computeHaltonJitter(uint32_t frameIndex, uint32_t phaseCount) noexcept;

    [[nodiscard]] bool movedThisFrame() const noexcept { return cameraMovedThisFrame; }
    [[nodiscard]] bool cutThisFrame() const noexcept { return cameraCutThisFrame; }
    [[nodiscard]] uint32_t jitterPhaseCount() const noexcept { return currentJitterPhaseCount; }

    // stable gpu handles, accessed directly
    VmaAllocator allocator = nullptr;
    SwapChain& swapChain;
    GpuCameraData cameraData = {};
    // previous frame's unjittered view/proj for the current draw call (valid after updateCameraData)
    glm::mat4 framePrevView{1.0f};
    glm::mat4 framePrevProj{1.0f};
    glm::mat4 prevView{1.0f};
    glm::mat4 prevProj{1.0f};
    glm::mat4 prevViewProj{1.0f};
    glm::mat4 prevInvView{1.0f};
    glm::mat4 prevInvProj{1.0f};
    glm::mat4 prevJitteredInvProj{1.0f};
    glm::vec3 prevCameraPos{0.0f};
    glm::vec2 prevJitterOffset{0.0f, 0.0f};
    float prevNearZ = 0.1f;
    bool hasPrevFrame = false;
    std::array<void*, 2> cameraBuffersMapped = {nullptr, nullptr};
    std::array<vk::raii::Buffer, 2> cameraBuffers = {nullptr, nullptr};
    std::array<VmaAllocation, 2> cameraBuffersMemory = {nullptr, nullptr};
    std::array<vk::DeviceAddress, 2> cameraBufferAddresses = {0, 0};

private:
    void updateVectors();
    void updateProjection(vk::Extent2D renderExtent, vk::Extent2D displayExtent);

    // orientation in radians
    float yaw = -glm::half_pi<float>(); // facing -Z initially
    float pitch = 0.0f;

    // recomputed each frame
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};
    glm::vec3 worldUp{0.0f, 1.0f, 0.0f};

    float fov = glm::radians(45.0f); // vertical FOV
    float nearPlane = 0.1f;
    float farPlane = 1000.0f;
    bool projDirty = true;
    vk::Extent2D lastRenderExtent{};
    vk::Extent2D lastDisplayExtent{};
    uint32_t currentJitterPhaseCount = 8u;
    bool cameraMovedThisFrame = true;
    bool cameraCutThisFrame = true;
    bool pendingCut = true;
    glm::vec3 prevForward{0.0f, 0.0f, -1.0f};
    float prevFov = glm::radians(45.0f);

    static constexpr float kPitchLimit = glm::radians(89.0f);
    static constexpr float kMouseSensitivity = 0.002f; // rad/pixel
    static constexpr float kFovMin = glm::radians(10.0f);
    static constexpr float kFovMax = glm::radians(150.0f);
};
