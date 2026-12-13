#include "vk_camera.hpp"
#include "Constants.h"
#include "static_headers/logger.hpp"
#include "util/vk_tracy.hpp"
#include "util/vk_utils.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace
{
    [[nodiscard]] float haltonSequence(uint32_t index, uint32_t base) noexcept
    {
        float result = 0.0f;
        float invBase = 1.0f / static_cast<float>(base);
        float factor = invBase;
        uint32_t i = index;
        while (i > 0u) {
            result += factor * static_cast<float>(i % base);
            i /= base;
            factor *= invBase;
        }
        return result;
    }

    [[nodiscard]] bool matricesDiffer(const glm::mat4& a, const glm::mat4& b, float eps = 1e-6f) noexcept
    {
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (std::abs(a[c][r] - b[c][r]) > eps) {
                    return true;
                }
            }
        }
        return false;
    }
} // namespace

Camera::Camera(SwapChain& swapChain) : swapChain(swapChain)
{
    // default until focusOn() is called
    cameraData.cameraPos = glm::vec3(2.0f, 2.0f, 6.0f);
    updateProjection(swapChain.swapChainExtent, swapChain.swapChainExtent);
}

void Camera::focusOn(const glm::vec3& target, float distance)
{
    // above and behind so the model stays clear of nearPlane
    const float safeDistance = glm::max(distance, nearPlane * 4.0f);
    lookAt(target + glm::vec3(safeDistance * 0.55f, safeDistance * 0.4f, safeDistance * 0.85f), target);
}

void Camera::lookAt(const glm::vec3& position, const glm::vec3& target)
{
    cameraData.cameraPos = position;

    const glm::vec3 toTarget = target - position;
    const float len = glm::length(toTarget);
    if (len < 1e-5f) {
        return;
    }

    const glm::vec3 dir = toTarget / len;
    // Invert Camera::updateVectors() basis:
    //   forward.x = cos(pitch)*sin(yaw)
    //   forward.y = -sin(pitch)
    //   forward.z = cos(pitch)*cos(yaw)
    pitch = glm::clamp(glm::asin(glm::clamp(-dir.y, -1.0f, 1.0f)), -kPitchLimit, kPitchLimit);
    yaw = glm::atan(dir.x, dir.z);
    pendingCut = true;
}

void Camera::teleportTo(const glm::vec3& position)
{
    cameraData.cameraPos = position;
    pendingCut = true;
}

Camera::~Camera()
{
    for (size_t i = 0; i < cameraBuffersMemory.size(); ++i) {
        if (cameraBuffersMemory[i] == nullptr) {
            continue;
        }

        if (cameraBuffersMapped[i] != nullptr) {
            vmaUnmapMemory(allocator, cameraBuffersMemory[i]);
            cameraBuffersMapped[i] = nullptr;
        }
        destroyVmaBuffer(allocator, cameraBuffers[i], cameraBuffersMemory[i]);
    }
}

void Camera::createBuffers(const Device& device, const VkAllocator& vkAllocator)
{
    logInfo("createBuffers() started", "Camera");
    allocator = vkAllocator.allocator;
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        constexpr vk::DeviceSize bufferSize = sizeof(GpuCameraData);
        vk::raii::Buffer buffer({});
        VmaAllocation bufferMem = nullptr;
        createBuffer(bufferSize,
                     vk::BufferUsageFlagBits2::eUniformBuffer | vk::BufferUsageFlagBits2::eStorageBuffer |
                         vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, buffer,
                     bufferMem, allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("CameraUniformBuffer_{}", i));
        cameraBuffers[i] = std::move(buffer);
        cameraBuffersMemory[i] = bufferMem;
        void* data = nullptr;
        vmaMapMemory(allocator, bufferMem, &data);
        cameraBuffersMapped[i] = data;
        cameraBufferAddresses[i] = device.vkdevice.getBufferAddress({.buffer = *cameraBuffers[i]});
    }
}

void Camera::moveForward(float delta) { cameraData.cameraPos += forward * delta; }
void Camera::moveRight(float delta) { cameraData.cameraPos += right * delta; }
void Camera::moveUp(float delta) { cameraData.cameraPos += worldUp * delta; }

void Camera::rotate(float yawDelta, float pitchDelta)
{
    yaw += yawDelta * kMouseSensitivity;
    pitch += pitchDelta * kMouseSensitivity;
    pitch = glm::clamp(pitch, -kPitchLimit, kPitchLimit);
}

void Camera::setFov(float fovVerticalDegrees)
{
    fov = glm::clamp(glm::radians(fovVerticalDegrees), kFovMin, kFovMax);
    projDirty = true;
}

void Camera::addFov(float deltaDegrees) { setFov(glm::degrees(fov) + deltaDegrees); }

void Camera::updateVectors()
{
    forward.x = glm::cos(pitch) * glm::sin(yaw);
    forward.y = -glm::sin(pitch);
    forward.z = glm::cos(pitch) * glm::cos(yaw);
    forward = glm::normalize(forward);

    right = glm::normalize(glm::cross(forward, worldUp));
}

uint32_t Camera::computeJitterPhaseCount(vk::Extent2D renderExtent, vk::Extent2D displayExtent) noexcept
{
    if (renderExtent.width == 0u || renderExtent.height == 0u || displayExtent.width == 0u ||
        displayExtent.height == 0u) {
        return 8u;
    }
    const float sx = static_cast<float>(displayExtent.width) / static_cast<float>(renderExtent.width);
    const float sy = static_cast<float>(displayExtent.height) / static_cast<float>(renderExtent.height);
    return std::max(8u, static_cast<uint32_t>(std::lround(8.0f * sx * sy)));
}

glm::vec2 Camera::computeHaltonJitter(uint32_t frameIndex, uint32_t phaseCount) noexcept
{
    const uint32_t safePhase = std::max(phaseCount, 1u);
    const uint32_t sampleIdx = (frameIndex % safePhase) + 1u;
    return glm::vec2(haltonSequence(sampleIdx, 2u) - 0.5f, haltonSequence(sampleIdx, 3u) - 0.5f);
}

void Camera::updateProjection(vk::Extent2D renderExtent, vk::Extent2D displayExtent)
{
    const float displayW = static_cast<float>(std::max(displayExtent.width, 1u));
    const float displayH = static_cast<float>(std::max(displayExtent.height, 1u));
    const float aspect = displayW / displayH;

    // reverse-Z RH [0, 1] finite far plane (near -> 1.0, far -> 0.0) with Vulkan Y-flip
    const float focal = 1.0f / glm::tan(fov * 0.5f);
    const float denom = farPlane - nearPlane;
    glm::mat4 proj(0.0f);
    proj[0][0] = focal / aspect;
    proj[1][1] = -focal;
    proj[2][2] = nearPlane / denom;
    proj[2][3] = -1.0f;
    proj[3][2] = (farPlane * nearPlane) / denom;

    cameraData.proj = proj;
    cameraData.nearZ = nearPlane;
    cameraData.farZ = farPlane;
    cameraData.renderTargetSize = glm::vec2(static_cast<float>(std::max(renderExtent.width, 1u)),
                                            static_cast<float>(std::max(renderExtent.height, 1u)));
    cameraData.invRenderTargetSize = 1.0f / cameraData.renderTargetSize;

    lastRenderExtent = renderExtent;
    lastDisplayExtent = displayExtent;
    projDirty = false;
}

void Camera::updateCameraData(uint8_t currentImage, vk::Extent2D renderExtent, vk::Extent2D displayExtent,
                              bool enableJitter, uint32_t jitterFrameIndex)
{
    ZoneScopedN("Camera::updateCameraData");

    if (displayExtent.width == 0u || displayExtent.height == 0u) {
        displayExtent = swapChain.swapChainExtent;
    }
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        renderExtent = displayExtent;
    }

    updateVectors();

    const bool extentChanged = (renderExtent != lastRenderExtent) || (displayExtent != lastDisplayExtent);
    if (projDirty || extentChanged) {
        updateProjection(renderExtent, displayExtent);
    }

    // strictly unjittered primary matrices for culling, Hi-Z, motion vectors, and DLSS/NRD
    cameraData.view = glm::lookAt(cameraData.cameraPos, cameraData.cameraPos + forward, worldUp);
    cameraData.viewProj = cameraData.proj * cameraData.view;
    cameraData.invView = glm::inverse(cameraData.view);
    cameraData.invProj = glm::inverse(cameraData.proj);
    cameraData.invViewProj = glm::inverse(cameraData.viewProj);

    // subpixel Halton(2, 3) jitter for raster + primary barycentrics + RT primary-hit reconstruction
    currentJitterPhaseCount = computeJitterPhaseCount(renderExtent, displayExtent);
    const glm::vec2 jitter =
        enableJitter ? computeHaltonJitter(jitterFrameIndex, currentJitterPhaseCount) : glm::vec2(0.0f, 0.0f);
    glm::mat4 jitteredProj = cameraData.proj;
    // in RH proj (clip.w = -view.z), +2*j/size on col 2 shifts projected pixel by -j so pixel center samples +j
    jitteredProj[2][0] += 2.0f * jitter.x / cameraData.renderTargetSize.x;
    jitteredProj[2][1] += 2.0f * jitter.y / cameraData.renderTargetSize.y;

    cameraData.jitterOffset = jitter;
    cameraData.jitteredProj = jitteredProj;
    cameraData.jitteredViewProj = jitteredProj * cameraData.view;
    cameraData.jitteredInvProj = glm::inverse(jitteredProj);

    if (!hasPrevFrame) {
        prevView = cameraData.view;
        prevProj = cameraData.proj;
        prevViewProj = cameraData.viewProj;
        prevInvView = cameraData.invView;
        prevInvProj = cameraData.invProj;
        prevJitteredInvProj = cameraData.jitteredInvProj;
        prevCameraPos = cameraData.cameraPos;
        prevJitterOffset = jitter;
        prevNearZ = cameraData.nearZ;
        prevForward = forward;
        prevFov = fov;
        hasPrevFrame = true;
        cameraMovedThisFrame = true;
        cameraCutThisFrame = true;
    } else {
        cameraMovedThisFrame =
            extentChanged || matricesDiffer(cameraData.view, prevView) || matricesDiffer(cameraData.proj, prevProj);
        const float jumpDist = glm::length(cameraData.cameraPos - prevCameraPos);
        const float dirDot = glm::dot(forward, prevForward);
        cameraCutThisFrame =
            pendingCut || extentChanged || (jumpDist > 5.0f) || (dirDot < 0.5f) || (std::abs(fov - prevFov) > 1e-3f);
    }
    pendingCut = false;

    framePrevView = prevView;
    framePrevProj = prevProj;
    cameraData.prevViewProj = prevViewProj;
    cameraData.prevInvView = prevInvView;
    cameraData.prevInvProj = prevInvProj;
    cameraData.prevJitteredInvProj = prevJitteredInvProj;
    cameraData.prevCameraPos = prevCameraPos;
    cameraData.prevJitterOffset = prevJitterOffset;
    cameraData.prevNearZ = prevNearZ;
    cameraData.padJitter = glm::vec2(0.0f, 0.0f);

    std::memcpy(cameraBuffersMapped[currentImage], &cameraData, sizeof(cameraData));

    prevView = cameraData.view;
    prevProj = cameraData.proj;
    prevViewProj = cameraData.viewProj;
    prevInvView = cameraData.invView;
    prevInvProj = cameraData.invProj;
    prevJitteredInvProj = cameraData.jitteredInvProj;
    prevCameraPos = cameraData.cameraPos;
    prevJitterOffset = jitter;
    prevNearZ = cameraData.nearZ;
    prevForward = forward;
    prevFov = fov;
}
