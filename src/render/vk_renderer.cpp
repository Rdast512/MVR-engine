#include "vk_renderer.hpp"
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"
#include "../util/vk_utils.hpp"
#include "push_data.hpp"
#if ENGINE_ENABLE_IMGUI
    #include "imgui.h"
    #include "imgui_impl_vulkan.h"
#endif

#include <array>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>

Renderer::Renderer(Device& device, SwapChain& swapChain, const VkAllocator& allocator, FrameSync& frameSync,
                   const Scene& scene, const AssetBuffers& assetBuffers, FrameData& frameData,
                   DescriptorManager& descriptorManager, ShaderObjects& shaderObjects, Camera& camera,
                   VkTracyContext* tracyContext, bool imguiEnabled) :
    device(device), swapChain(swapChain), allocator(allocator), frameSync(frameSync), assetBuffers(assetBuffers),
    frameData(frameData), descriptorManager(descriptorManager), shaderObjects(shaderObjects), camera(camera),
    dgc(device, allocator, scene, assetBuffers, frameData, descriptorManager, shaderObjects),
    hizPyramid(device, allocator, descriptorManager), gpuCulling(device, allocator, descriptorManager),
    tracyContext(tracyContext), imguiEnabled(imguiEnabled)
{
    dgc.init();
    hizPyramid.init(shaderObjects);
    gpuCulling.init(shaderObjects);

    // ENGINE_DEBUG_VIEW=<name> selects an initial debug view for captures and automated runs
    if (const char* envView = std::getenv("ENGINE_DEBUG_VIEW"); envView != nullptr && *envView != '\0') {
        if (const std::optional<DebugView> parsed = findDebugViewByName(envView)) {
            const uint32_t features = availableDebugFeatures();
            if (isDebugViewAvailable(*parsed, features)) {
                debugView.select(*parsed);
                if (const char* envParam = std::getenv("ENGINE_DEBUG_PARAM");
                    envParam != nullptr && *envParam != '\0') {
                    debugView.param = static_cast<uint32_t>(std::strtoul(envParam, nullptr, 10));
                    debugView.sanitize(features);
                }
                logInfo(std::format("Initial debug view: {} (param={})", debugViewSpec(*parsed).name, debugView.param),
                        "Renderer");
            } else {
                logError(std::format("ENGINE_DEBUG_VIEW='{}' unavailable ({})", envView,
                                     debugViewUnavailableReason(*parsed, features)),
                         "Renderer");
            }
        } else {
            logError(std::format("ENGINE_DEBUG_VIEW='{}' is unknown", envView), "Renderer");
        }
    }
}

uint32_t Renderer::availableDebugFeatures() const noexcept
{
    // future passes OR in Material, RayTracing, Sharc, Nrc, Dlss when active
    return DebugViewFeature::GeometryRaster | DebugViewFeature::Culling;
}

Renderer::~Renderer()
{
    destroyAttachment(colorAttachment);
    destroyAttachment(depthAttachment);
}

void Renderer::setTracyContext(VkTracyContext* tracyContextIn) { tracyContext = tracyContextIn; }

bool Renderer::hasStencilComponent(vk::Format format) noexcept
{
    return format == vk::Format::eD32SfloatS8Uint || format == vk::Format::eD24UnormS8Uint ||
        format == vk::Format::eD16UnormS8Uint;
}

vk::Format Renderer::findDepthFormat() const
{
    // reverse-Z D32_SFLOAT depth precision (sampled by Hi-Z build)
    constexpr std::array kCandidates = {vk::Format::eD32Sfloat};
    return findSupportedFormat(device.physicalDevice, kCandidates, vk::ImageTiling::eOptimal,
                               vk::FormatFeatureFlagBits::eDepthStencilAttachment |
                                   vk::FormatFeatureFlagBits::eSampledImage);
}

void Renderer::destroyAttachment(AttachmentImage& target)
{
    if (target.sampledHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.sampledHeapIndex);
        target.sampledHeapIndex = kNoneIndex;
    }
    // view references the image, release it first
    target.view = nullptr;
    destroyVmaImage(allocator.allocator, target.image, target.memory);
}

void Renderer::createAttachment(AttachmentImage& target, const AttachmentDesc& desc)
{
    destroyAttachment(target);
    allocator.createImage2D(swapChain.swapChainExtent.width, swapChain.swapChainExtent.height, 1, device.msaaSamples,
                            desc.format, desc.usage, target.image, target.memory,
                            std::format("{}Memory", desc.debugName));
    setDebugName(device.vkdevice, target.image, desc.debugName);

    vk::raii::CommandBuffer& cmd = frameSync.commandBuffers[0];
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    transitionImageLayout(
        &cmd, target.image, vk::ImageLayout::eUndefined, desc.layout,
        {.aspectMask = desc.barrierAspect, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1});
    submitAndWait(cmd, device.graphicsQueue);
    target.view = createImageView(device.vkdevice, *target.image, desc.format, desc.viewAspect, 1);
}

void Renderer::createColorResources()
{
    if (swapChain.swapChainImageFormat == vk::Format::eUndefined) {
        return;
    }
    createAttachment(colorAttachment,
                     {.format = swapChain.swapChainImageFormat,
                      .usage = vk::ImageUsageFlagBits::eColorAttachment,
                      .viewAspect = vk::ImageAspectFlagBits::eColor,
                      .barrierAspect = vk::ImageAspectFlagBits::eColor,
                      .layout = vk::ImageLayout::eColorAttachmentOptimal,
                      .debugName = "ColorImage"});
}

void Renderer::createDepthResources()
{
    depthFormat = findDepthFormat();
    logInfo(std::format("Depth format selected: {}", vk::to_string(depthFormat)), "Renderer");

    // view stays depth-only; barriers cover stencil too when separateDepthStencilLayouts is off
    vk::ImageAspectFlags barrierAspect = vk::ImageAspectFlagBits::eDepth;
    if (hasStencilComponent(depthFormat)) {
        barrierAspect |= vk::ImageAspectFlagBits::eStencil;
    }
    createAttachment(depthAttachment,
                     {.format = depthFormat,
                      .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
                      .viewAspect = vk::ImageAspectFlagBits::eDepth,
                      .barrierAspect = barrierAspect,
                      .layout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                      .debugName = "DepthImage"});

    const vk::ImageViewCreateInfo depthSampleViewInfo{
        .image = *depthAttachment.image,
        .viewType = vk::ImageViewType::e2D,
        .format = depthFormat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eDepth,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    depthAttachment.sampledHeapIndex = descriptorManager.writeImageDescriptor(
        depthSampleViewInfo, vk::DescriptorType::eSampledImage, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
}

void Renderer::rebuildSwapchainResources()
{
    frameSync.recreate(static_cast<uint32_t>(swapChain.swapChainImages.size()));
    createColorResources();
    createDepthResources();
    hizPyramid.recreate(swapChain.swapChainExtent);
    gpuCulling.onResize();
    // aspect ratio follows the new extent
    camera.setFov(camera.getFovDegrees());
}

void Renderer::drawFrame()
{
    ZoneScopedN("Renderer::drawFrame");
    vmaSetCurrentFrameIndex(allocator.allocator, frameNumber++);
    allocator.tracyPlotMemoryBudget();
    assetBuffers.tracyPlotResources();
    frameData.tracyPlotResources();

    auto& deviceRef = device.vkdevice;
    auto& graphicsQueue = device.graphicsQueue;
    auto& presentQueue = device.presentQueue;
    auto& swapChainKHR = swapChain.swapChain;
    auto& fence = *frameSync.inFlightFences[currentFrame];
    auto& presentSemaphore = *frameSync.presentCompleteSemaphore[currentFrame];
    auto& commandBuffer = frameSync.commandBuffers[currentFrame];

    {
        ZoneScopedN("FenceWait");
        while (vk::Result::eTimeout == deviceRef.waitForFences(fence, vk::True, UINT64_MAX))
            ;
    }

    // after the fence: this slot's camera buffer is no longer read by the GPU
    camera.updateCameraData(currentFrame);

    vk::Result result{};
    uint32_t imageIndex{0};
    {
        ZoneScopedN("AcquireImage");
        auto acquired = swapChainKHR.acquireNextImage(UINT64_MAX, presentSemaphore, nullptr);
        result = acquired.result;
        imageIndex = acquired.value;
    }

    if (result == vk::Result::eErrorOutOfDateKHR) {
        swapChain.recreateSwapChain();
        rebuildSwapchainResources();
        return;
    }

    if (result != vk::Result::eSuccess && result != vk::Result::eSuboptimalKHR) {
        throw std::runtime_error("failed to acquire swap chain image!");
    }
    lastSwapchainImageIndex = imageIndex;

    // keep active debug view valid if runtime toggles disable its backing subsystem
    debugView.sanitize(availableDebugFeatures());

    if (shaderObjects.isDgcEnabled) {
        dgc.updateSequences(currentFrame);
    }
    gpuCulling.beginFrame(currentFrame, camera, frameData, hizPyramid, swapChain.swapChainExtent);
    {
        ZoneScopedN("UpdateUBO");
        frameData.updateFrame(currentFrame, debugView.packGpu(), gpuCulling.visibleMeshletsAddress(currentFrame));
    }

    deviceRef.resetFences(fence);
    commandBuffer.reset();
    {
        ZoneScopedN("RecordCommandBuffer");
        recordCommandBuffer(imageIndex);
    }

    const vk::SemaphoreSubmitInfo waitSemaphoreInfo = {.semaphore = presentSemaphore,
                                                       .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput};

    const vk::CommandBufferSubmitInfo commandBufferInfo = {.commandBuffer = *commandBuffer};

    auto& renderSemaphore = *frameSync.renderFinishedSemaphore[imageIndex];
    // eAllCommands covers TransitionToPresent's dstStage=eNone layout transition before present
    const vk::SemaphoreSubmitInfo signalSemaphoreInfo = {.semaphore = renderSemaphore,
                                                         .stageMask = vk::PipelineStageFlagBits2::eAllCommands};

    const vk::SubmitInfo2 submitInfo{.waitSemaphoreInfoCount = 1,
                                     .pWaitSemaphoreInfos = &waitSemaphoreInfo,
                                     .commandBufferInfoCount = 1,
                                     .pCommandBufferInfos = &commandBufferInfo,
                                     .signalSemaphoreInfoCount = 1,
                                     .pSignalSemaphoreInfos = &signalSemaphoreInfo};
    {
        ZoneScopedN("QueueSubmit");
        graphicsQueue.submit2(submitInfo, fence);
    }

    const vk::PresentInfoKHR presentInfoKHR{.waitSemaphoreCount = 1,
                                            .pWaitSemaphores = &renderSemaphore,
                                            .swapchainCount = 1,
                                            .pSwapchains = &*swapChainKHR,
                                            .pImageIndices = &imageIndex};
    {
        ZoneScopedN("Present");
        result = presentQueue.presentKHR(presentInfoKHR);
    }

    if (result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eSuboptimalKHR) {
        swapChain.recreateSwapChain();
        rebuildSwapchainResources();
    } else if (result != vk::Result::eSuccess) {
        throw std::runtime_error("failed to present swap chain image!");
    }

    currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}

void Renderer::recordCommandBuffer(uint32_t imageIndex)
{
    ZoneScoped;
    auto& cmd = frameSync.commandBuffers[currentFrame];

#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyContext != nullptr && tracyContext->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyContext->getHandle() : nullptr;
#endif

    cmd.begin({});

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    vk::ImageAspectFlags depthBarrierAspect = vk::ImageAspectFlagBits::eDepth;
    if (hasStencilComponent(depthFormat)) {
        depthBarrierAspect |= vk::ImageAspectFlagBits::eStencil;
    }
    const vk::ImageSubresourceRange depthRange{depthBarrierAspect, 0, 1, 0, 1};
    {
        ZoneScopedN("TransitionToRender");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneTransitionToRender, *cmd, "GPU_TransitionToRender", gpuTrace);
#endif
        // serialize shared MSAA color/depth attachments against the previous in-flight frame's endRendering stores
        const std::array<vk::ImageMemoryBarrier2, 3> preRenderBarriers = {
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eNone,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eUndefined,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = swapChain.swapChainImages[imageIndex],
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *colorAttachment.image,
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests |
                                        vk::PipelineStageFlagBits2::eComputeShader,
                                    .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests,
                                    .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *depthAttachment.image,
                                    .subresourceRange = depthRange}};
        cmd.pipelineBarrier2(
            vk::DependencyInfo{.imageMemoryBarrierCount = static_cast<uint32_t>(preRenderBarriers.size()),
                               .pImageMemoryBarriers = preRenderBarriers.data()});
    }

    // GPU scene update expands static node-instance links into DeviceOnly GpuNodeInstance[] for both culled and DGC
    {
        ZoneScopedN("SceneUpdate");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneSceneUpdate, *cmd, "GPU_SceneUpdate", gpuTrace);
#endif
        gpuCulling.recordSceneUpdate(cmd, currentFrame, frameData);
    }

    // nvidia compressed clear needs all-0 or all-1 components (BestPractices-NVIDIA-ClearColor-NotCompressed)
    const vk::ClearValue clearColor = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f);
    // reverse-Z depth clears to 0.0 (far plane)
    const vk::ClearValue clearDepth = vk::ClearDepthStencilValue(0.0f, 0);
    const RasterVariant rasterVariant = debugView.rasterVariant();
    const bool isHiZDebug = (debugView.view == DebugView::HiZPyramid);
    const vk::Viewport viewport(0.0f, 0.0f, static_cast<float>(swapChain.swapChainExtent.width),
                                static_cast<float>(swapChain.swapChainExtent.height), 0.0f, 1.0f);
    const vk::Rect2D scissor(vk::Offset2D(0, 0), swapChain.swapChainExtent);

    const auto drawImGuiIfNeeded = [&]()
    {
#if ENGINE_ENABLE_IMGUI
        if (imguiEnabled && !isHiZDebug) {
            ZoneScopedN("RenderImGui");
    #ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneImGui, *cmd, "GPU_ImGui", gpuTrace);
    #endif
            if (ImGui::GetDrawData() != nullptr) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), *cmd);
            }
        }
#endif
    };

    if (shaderObjects.isDgcEnabled) {
        const vk::RenderingAttachmentInfo colorAttachmentInfo = {
            .imageView = colorAttachment.view,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .resolveMode = vk::ResolveModeFlagBits::eAverage,
            .resolveImageView = swapChain.swapChainImageViews[imageIndex],
            .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = clearColor};
        const vk::RenderingAttachmentInfo depthAttachmentInfo = {.imageView = depthAttachment.view,
                                                                 .imageLayout =
                                                                     vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                                 .loadOp = vk::AttachmentLoadOp::eClear,
                                                                 .storeOp = vk::AttachmentStoreOp::eStore,
                                                                 .clearValue = clearDepth};
        const vk::RenderingInfo renderingInfo = {.renderArea = {.offset = {0, 0}, .extent = swapChain.swapChainExtent},
                                                 .layerCount = 1,
                                                 .colorAttachmentCount = 1,
                                                 .pColorAttachments = &colorAttachmentInfo,
                                                 .pDepthAttachment = &depthAttachmentInfo};
        {
            ZoneScopedN("DgcPreprocess");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneDgcPreprocess, *cmd, "GPU_DgcPreprocess", gpuTrace);
#endif
            shaderObjects.bindMeshState(cmd, rasterVariant);
            cmd.setViewportWithCount(viewport);
            cmd.setScissorWithCount(scissor);
            cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
            cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
            dgc.recordPreprocess(cmd, rasterVariant);
        }

        cmd.beginRendering(renderingInfo);
        {
            ZoneScopedN("DrawCalls");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneDrawCalls, *cmd, "GPU_DrawCalls", gpuTrace);
#endif
            dgc.recordExecute(cmd, rasterVariant);
        }
        drawImGuiIfNeeded();
        cmd.endRendering();

        {
            ZoneScopedN("HiZBuild");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneHiZBuild, *cmd, "GPU_HiZBuild", gpuTrace);
#endif
            hizPyramid.build(cmd, *depthAttachment.image, depthAttachment.sampledHeapIndex, swapChain.swapChainExtent,
                             device.msaaSamples);
        }
    } else {
        const bool runPhase2 = gpuCulling.shouldRunPhase2();
        const bool rebuildHiZ = gpuCulling.shouldRebuildHiZ();

        {
            ZoneScopedN("CullPhase1");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneCullPhase1, *cmd, "GPU_CullPhase1", gpuTrace);
#endif
            gpuCulling.recordPhase1(cmd, currentFrame, frameData);
        }

        const vk::RenderingAttachmentInfo phase1ColorInfo = {
            .imageView = colorAttachment.view,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .resolveMode = runPhase2 ? vk::ResolveModeFlagBits::eNone : vk::ResolveModeFlagBits::eAverage,
            .resolveImageView = runPhase2 ? vk::ImageView{} : swapChain.swapChainImageViews[imageIndex],
            .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = clearColor};
        const vk::RenderingAttachmentInfo phase1DepthInfo = {.imageView = depthAttachment.view,
                                                             .imageLayout =
                                                                 vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                             .loadOp = vk::AttachmentLoadOp::eClear,
                                                             .storeOp = vk::AttachmentStoreOp::eStore,
                                                             .clearValue = clearDepth};
        const vk::RenderingInfo phase1RenderingInfo = {
            .renderArea = {.offset = {0, 0}, .extent = swapChain.swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &phase1ColorInfo,
            .pDepthAttachment = &phase1DepthInfo};

        cmd.beginRendering(phase1RenderingInfo);
        {
            ZoneScopedN("RasterPhase1");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneRasterPhase1, *cmd, "GPU_RasterPhase1", gpuTrace);
#endif
            shaderObjects.bindCulledMeshState(cmd, rasterVariant);
            cmd.setViewportWithCount(viewport);
            cmd.setScissorWithCount(scissor);
            cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
            cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
            const MeshCulledPushData push{
                .frameRoot = frameData.frameRootAddress(currentFrame),
                .dispatchArgs = gpuCulling.dispatchArgsAddress(currentFrame),
                .phase = 0u,
                .pad0 = 0u,
            };
            cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
            cmd.drawMeshTasksIndirect2EXT(vk::DrawIndirect2InfoKHR{
                .addressRange = {.address =
                                     gpuCulling.dispatchArgsAddress(currentFrame) + GpuCulling::kPhase1DrawOffset,
                                 .size = 12u,
                                 .stride = 12u},
                .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                .drawCount = 1u,
            });
        }
        if (!runPhase2) {
            drawImGuiIfNeeded();
        }
        cmd.endRendering();

        if (rebuildHiZ) {
            ZoneScopedN("HiZBuild1");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneHiZBuild1, *cmd, "GPU_HiZBuild1", gpuTrace);
#endif
            hizPyramid.build(cmd, *depthAttachment.image, depthAttachment.sampledHeapIndex, swapChain.swapChainExtent,
                             device.msaaSamples);
        }

        if (runPhase2) {
            {
                ZoneScopedN("CullPhase2");
#ifdef TRACY_ENABLE
                TracyVkNamedZone(gpuCtx, gpuZoneCullPhase2, *cmd, "GPU_CullPhase2", gpuTrace);
#endif
                gpuCulling.recordPhase2(cmd, currentFrame, frameData);
            }

            // serialize Phase 1 MSAA color (and depth when Hi-Z build was skipped under freeze) before Phase 2 eLoad
            std::array<vk::ImageMemoryBarrier2, 2> phase2Barriers = {
                vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                        .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                        .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                        .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentRead |
                                            vk::AccessFlagBits2::eColorAttachmentWrite,
                                        .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                        .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .image = *colorAttachment.image,
                                        .subresourceRange = colorRange},
                vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                            vk::PipelineStageFlagBits2::eLateFragmentTests,
                                        .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                        .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                            vk::PipelineStageFlagBits2::eLateFragmentTests,
                                        .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                            vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                        .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                        .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .image = *depthAttachment.image,
                                        .subresourceRange = depthRange},
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{
                .imageMemoryBarrierCount = rebuildHiZ ? 1u : 2u,
                .pImageMemoryBarriers = phase2Barriers.data(),
            });

            const vk::RenderingAttachmentInfo phase2ColorInfo = {
                .imageView = colorAttachment.view,
                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .resolveMode = vk::ResolveModeFlagBits::eAverage,
                .resolveImageView = swapChain.swapChainImageViews[imageIndex],
                .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eLoad,
                .storeOp = vk::AttachmentStoreOp::eStore};
            const vk::RenderingAttachmentInfo phase2DepthInfo = {.imageView = depthAttachment.view,
                                                                 .imageLayout =
                                                                     vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                                 .loadOp = vk::AttachmentLoadOp::eLoad,
                                                                 .storeOp = vk::AttachmentStoreOp::eStore};
            const vk::RenderingInfo phase2RenderingInfo = {
                .renderArea = {.offset = {0, 0}, .extent = swapChain.swapChainExtent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &phase2ColorInfo,
                .pDepthAttachment = &phase2DepthInfo};

            cmd.beginRendering(phase2RenderingInfo);
            {
                ZoneScopedN("RasterPhase2");
#ifdef TRACY_ENABLE
                TracyVkNamedZone(gpuCtx, gpuZoneRasterPhase2, *cmd, "GPU_RasterPhase2", gpuTrace);
#endif
                shaderObjects.bindCulledMeshState(cmd, rasterVariant);
                cmd.setViewportWithCount(viewport);
                cmd.setScissorWithCount(scissor);
                cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
                cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
                const MeshCulledPushData push{
                    .frameRoot = frameData.frameRootAddress(currentFrame),
                    .dispatchArgs = gpuCulling.dispatchArgsAddress(currentFrame),
                    .phase = 1u,
                    .pad0 = 0u,
                };
                cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
                cmd.drawMeshTasksIndirect2EXT(vk::DrawIndirect2InfoKHR{
                    .addressRange = {.address =
                                         gpuCulling.dispatchArgsAddress(currentFrame) + GpuCulling::kPhase2DrawOffset,
                                     .size = 12u,
                                     .stride = 12u},
                    .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                    .drawCount = 1u,
                });
            }
            drawImGuiIfNeeded();
            cmd.endRendering();

            if (rebuildHiZ) {
                ZoneScopedN("HiZBuild2");
#ifdef TRACY_ENABLE
                TracyVkNamedZone(gpuCtx, gpuZoneHiZBuild2, *cmd, "GPU_HiZBuild2", gpuTrace);
#endif
                hizPyramid.build(cmd, *depthAttachment.image, depthAttachment.sampledHeapIndex,
                                 swapChain.swapChainExtent, device.msaaSamples);
            }
        }

        if (frameData.nodeInstanceCount > 0u) {
            gpuCulling.recordReadback(cmd, currentFrame);
        }
    }

    if (isHiZDebug) {
        ZoneScopedN("HiZDebugOverlay");
        // serialize MSAA color, resolved swapchain, and depth writes from the main pass before fullscreen overlay
        const std::array<vk::ImageMemoryBarrier2, 3> overlayBarriers = {
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *colorAttachment.image,
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = swapChain.swapChainImages[imageIndex],
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests |
                                        vk::PipelineStageFlagBits2::eComputeShader,
                                    .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests,
                                    .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *depthAttachment.image,
                                    .subresourceRange = depthRange},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = static_cast<uint32_t>(overlayBarriers.size()),
            .pImageMemoryBarriers = overlayBarriers.data(),
        });

        const vk::RenderingAttachmentInfo overlayColorInfo{
            .imageView = colorAttachment.view,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .resolveMode = vk::ResolveModeFlagBits::eAverage,
            .resolveImageView = swapChain.swapChainImageViews[imageIndex],
            .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eDontCare,
            .storeOp = vk::AttachmentStoreOp::eStore,
        };
        const vk::RenderingAttachmentInfo overlayDepthInfo{
            .imageView = depthAttachment.view,
            .imageLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
        };
        const vk::RenderingInfo overlayRenderingInfo{
            .renderArea = {.offset = {0, 0}, .extent = swapChain.swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &overlayColorInfo,
            .pDepthAttachment = &overlayDepthInfo,
        };
        cmd.beginRendering(overlayRenderingInfo);
        cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
        cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
        hizPyramid.drawDebug(cmd, shaderObjects, frameData.frameRootAddress(currentFrame), swapChain.swapChainExtent,
                             device.msaaSamples);
#if ENGINE_ENABLE_IMGUI
        if (imguiEnabled) {
            if (ImGui::GetDrawData() != nullptr) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), *cmd);
            }
        }
#endif
        cmd.endRendering();
    }
    {
        ZoneScopedN("TransitionToPresent");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneTransitionToPresent, *cmd, "GPU_TransitionToPresent", gpuTrace);
#endif
        if (pendingSwapchainCopyBuffer) {
            const vk::Buffer dstBuffer = pendingSwapchainCopyBuffer;
            pendingSwapchainCopyBuffer = nullptr;

            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                                  vk::ImageLayout::eTransferSrcOptimal, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                  vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eColorAttachmentWrite,
                                  vk::AccessFlagBits2::eTransferRead);

            const vk::BufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                     .mipLevel = 0,
                                     .baseArrayLayer = 0,
                                     .layerCount = 1},
                .imageOffset = {0, 0, 0},
                .imageExtent = {swapChain.swapChainExtent.width, swapChain.swapChainExtent.height, 1}};
            cmd.copyImageToBuffer(swapChain.swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                                  dstBuffer, region);

            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                                  vk::ImageLayout::ePresentSrcKHR, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eCopy,
                                  vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eTransferRead, {});
        } else {
            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                                  vk::ImageLayout::ePresentSrcKHR, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                  vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eColorAttachmentWrite, {});
        }
    }

    if (tracyContext) {
        ZoneScopedN("TracyVkCollect");
        tracyContext->collect(cmd);
    }

    cmd.end();
}

void Renderer::waitIdle() const { device.vkdevice.waitIdle(); }
