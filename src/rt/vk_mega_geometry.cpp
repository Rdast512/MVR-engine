#include "vk_mega_geometry.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"
#include "../util/vk_utils.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <utility>

namespace
{
    constexpr const char* kClasPoolTracyName = "GPU/ClasPool";
    constexpr const char* kBlasPoolTracyName = "GPU/BlasPool";
    constexpr uint32_t kClusterMaxVertices = 64u;
    constexpr uint32_t kClusterMaxTriangles = 126u;

    struct TransientBuffer
    {
        VmaAllocator allocator = nullptr;
        vk::raii::Buffer buffer = nullptr;
        VmaAllocation memory = nullptr;
        void* mapped = nullptr;
        vk::DeviceAddress address = 0;
        vk::DeviceSize size = 0;

        TransientBuffer() = default;
        ~TransientBuffer() { destroy(); }

        TransientBuffer(const TransientBuffer&) = delete;
        TransientBuffer& operator=(const TransientBuffer&) = delete;
        TransientBuffer(TransientBuffer&& other) noexcept :
            allocator(std::exchange(other.allocator, nullptr)), buffer(std::move(other.buffer)),
            memory(std::exchange(other.memory, nullptr)), mapped(std::exchange(other.mapped, nullptr)),
            address(std::exchange(other.address, 0)), size(std::exchange(other.size, 0))
        {
        }
        TransientBuffer& operator=(TransientBuffer&& other) noexcept
        {
            if (this != &other) {
                destroy();
                allocator = std::exchange(other.allocator, nullptr);
                buffer = std::move(other.buffer);
                memory = std::exchange(other.memory, nullptr);
                mapped = std::exchange(other.mapped, nullptr);
                address = std::exchange(other.address, 0);
                size = std::exchange(other.size, 0);
            }
            return *this;
        }

        void destroy() noexcept
        {
            if (allocator != nullptr && memory != nullptr) {
                destroyVmaBuffer(allocator, buffer, memory);
            }
            mapped = nullptr;
            address = 0;
            size = 0;
        }
    };

    [[nodiscard]] TransientBuffer createDeviceTransient(vk::DeviceSize size, vk::BufferUsageFlags2 usage,
                                                        vk::DeviceSize minAlignment, VmaAllocator allocator,
                                                        const Device& device, std::string_view debugName)
    {
        TransientBuffer out;
        out.allocator = allocator;
        out.size = std::max<vk::DeviceSize>(size, 16);
        createBuffer(out.size, usage | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, out.buffer, out.memory, allocator, device.vkdevice,
                     device.queueFamilyIndices, debugName, 0, minAlignment);
        out.address = device.vkdevice.getBufferAddress({.buffer = *out.buffer});
        return out;
    }

    [[nodiscard]] TransientBuffer createHostTransient(vk::DeviceSize size, vk::BufferUsageFlags2 usage, bool hostCached,
                                                      VmaAllocator allocator, const Device& device,
                                                      std::string_view debugName)
    {
        TransientBuffer out;
        out.allocator = allocator;
        out.size = std::max<vk::DeviceSize>(size, 16);
        vk::MemoryPropertyFlags memProps =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        if (hostCached) {
            memProps |= vk::MemoryPropertyFlagBits::eHostCached;
        }
        createBuffer(out.size, usage | vk::BufferUsageFlagBits2::eShaderDeviceAddress, memProps, out.buffer, out.memory,
                     allocator, device.vkdevice, device.queueFamilyIndices, debugName,
                     VMA_ALLOCATION_CREATE_MAPPED_BIT);
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, out.memory, &info);
        out.mapped = info.pMappedData;
        out.address = device.vkdevice.getBufferAddress({.buffer = *out.buffer});
        return out;
    }

    void recordAsBuildToHostBarrier(const vk::raii::CommandBuffer& cmd)
    {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
            .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
            .dstStageMask = vk::PipelineStageFlagBits2::eHost,
            .dstAccessMask = vk::AccessFlagBits2::eHostRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
    }

    struct ClasBatch
    {
        bool isAlphaMasked = false;
        bool usesOmm = false;
        std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> buildInfos;
        std::vector<uint32_t> meshletRows;
        uint32_t totalVertices = 0;
        uint32_t totalTriangles = 0;

        TransientBuffer implicitBuffer;
        std::vector<vk::DeviceAddress> builtAddresses;
        std::vector<uint32_t> builtSizes;
    };

    [[nodiscard]] std::string formatMiB(vk::DeviceSize bytes)
    {
        constexpr double kMiB = 1024.0 * 1024.0;
        if (bytes >= 1024 * 1024) {
            return std::format("{:.2f} MiB", static_cast<double>(bytes) / kMiB);
        }
        return std::format("{:.1f} KiB", static_cast<double>(bytes) / 1024.0);
    }
} // namespace

ModelMegaGeometry::~ModelMegaGeometry() { destroy(); }

ModelMegaGeometry::ModelMegaGeometry(ModelMegaGeometry&& other) noexcept :
    allocator(std::exchange(other.allocator, nullptr)), clasPool(std::move(other.clasPool)),
    clasMemory(std::exchange(other.clasMemory, nullptr)), clasAddress(std::exchange(other.clasAddress, 0)),
    blasPool(std::move(other.blasPool)), blasMemory(std::exchange(other.blasMemory, nullptr)),
    blasAddress(std::exchange(other.blasAddress, 0)), primitiveBlasAddresses(std::move(other.primitiveBlasAddresses)),
    primitiveBlasFlags(std::move(other.primitiveBlasFlags)), clasCount(std::exchange(other.clasCount, 0)),
    opaqueClasCount(std::exchange(other.opaqueClasCount, 0)),
    alphaMaskedClasCount(std::exchange(other.alphaMaskedClasCount, 0)),
    ommAttachedClasCount(std::exchange(other.ommAttachedClasCount, 0)), blasCount(std::exchange(other.blasCount, 0)),
    clasWorstCaseBytes(std::exchange(other.clasWorstCaseBytes, 0)),
    clasCompactedBytes(std::exchange(other.clasCompactedBytes, 0)),
    blasWorstCaseBytes(std::exchange(other.blasWorstCaseBytes, 0)),
    blasCompactedBytes(std::exchange(other.blasCompactedBytes, 0))
{
}

ModelMegaGeometry& ModelMegaGeometry::operator=(ModelMegaGeometry&& other) noexcept
{
    if (this != &other) {
        destroy();
        allocator = std::exchange(other.allocator, nullptr);
        clasPool = std::move(other.clasPool);
        clasMemory = std::exchange(other.clasMemory, nullptr);
        clasAddress = std::exchange(other.clasAddress, 0);
        blasPool = std::move(other.blasPool);
        blasMemory = std::exchange(other.blasMemory, nullptr);
        blasAddress = std::exchange(other.blasAddress, 0);
        primitiveBlasAddresses = std::move(other.primitiveBlasAddresses);
        primitiveBlasFlags = std::move(other.primitiveBlasFlags);
        clasCount = std::exchange(other.clasCount, 0);
        opaqueClasCount = std::exchange(other.opaqueClasCount, 0);
        alphaMaskedClasCount = std::exchange(other.alphaMaskedClasCount, 0);
        ommAttachedClasCount = std::exchange(other.ommAttachedClasCount, 0);
        blasCount = std::exchange(other.blasCount, 0);
        clasWorstCaseBytes = std::exchange(other.clasWorstCaseBytes, 0);
        clasCompactedBytes = std::exchange(other.clasCompactedBytes, 0);
        blasWorstCaseBytes = std::exchange(other.blasWorstCaseBytes, 0);
        blasCompactedBytes = std::exchange(other.blasCompactedBytes, 0);
    }
    return *this;
}

void ModelMegaGeometry::destroy() noexcept
{
    if (allocator != nullptr) {
        destroyVmaBuffer(allocator, clasPool, clasMemory, kClasPoolTracyName);
        destroyVmaBuffer(allocator, blasPool, blasMemory, kBlasPoolTracyName);
    }
    clasAddress = 0;
    blasAddress = 0;
    clasCount = 0;
    opaqueClasCount = 0;
    alphaMaskedClasCount = 0;
    ommAttachedClasCount = 0;
    blasCount = 0;
    clasWorstCaseBytes = 0;
    clasCompactedBytes = 0;
    blasWorstCaseBytes = 0;
    blasCompactedBytes = 0;
    primitiveBlasAddresses.clear();
    primitiveBlasFlags.clear();
}

namespace
{
    [[nodiscard]] ModelMegaGeometry buildModelMegaGeometryImpl(const Device& device, const VkAllocator& allocator,
                                                               FrameSync* frameSync, RebarUploadRing* uploadRing,
                                                               const ModelMegaGeometryInput& input)
    {
        ZoneScopedN("MegaGeometry::buildModel");
        ModelMegaGeometry result;
        result.allocator = allocator.allocator;
        result.primitiveBlasAddresses.assign(input.modelPrimitives.size(), 0);
        result.primitiveBlasFlags.assign(input.modelPrimitives.size(), 0);

        const uint32_t totalMeshlets = static_cast<uint32_t>(input.scratchMeshlets.size());
        if (totalMeshlets == 0 || input.modelPrimitives.empty() || input.scratchMeshletVertices.empty()) {
            return result;
        }

        const auto& clasProps = device.capabilities.clusterAccelerationStructure;
        const vk::DeviceSize clasAlign = std::max<vk::DeviceSize>(clasProps.clusterByteAlignment, 128u);
        const vk::DeviceSize blasAlign = std::max<vk::DeviceSize>(clasProps.clusterBottomLevelByteAlignment, 128u);
        const vk::DeviceSize scratchAlign = std::max<vk::DeviceSize>(clasProps.clusterScratchByteAlignment, 128u);

        const auto runOneTimeCmd = [&](auto&& recordFn)
        {
            if (uploadRing != nullptr) {
                vk::raii::CommandBuffer& cmd = uploadRing->beginCommandBuffer();
                recordFn(cmd);
                uploadRing->waitTimeline(uploadRing->submitCommandBuffer(cmd));
            } else {
                vk::raii::CommandBuffer& cmd = frameSync->oneTimeGraphicsCommandBuffer;
                cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
                recordFn(cmd);
                submitAndWait(cmd, device.graphicsQueue);
            }
        };

        // 1. Gather per-meshlet local vertex positions so 8-bit MeshletTriangles index directly into
        // [0..vertexCount-1]. Transient only: CLAS bakes vertex positions internally, so this buffer is freed right
        // after build.
        std::vector<glm::vec3> compactedPositions(input.scratchMeshletVertices.size());
        for (size_t i = 0; i < input.scratchMeshletVertices.size(); ++i) {
            compactedPositions[i] = input.scratchPositions[input.scratchMeshletVertices[i]];
        }

        TransientBuffer compactedPosBuf =
            createDeviceTransient(static_cast<vk::DeviceSize>(compactedPositions.size()) * sizeof(glm::vec3),
                                  vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                                      vk::BufferUsageFlagBits2::eTransferDst,
                                  16u, allocator.allocator, device, "MegaGeomCompactedPositions");

        if (uploadRing != nullptr) {
            (void)uploadRing->copyHostBytesToDevice(*compactedPosBuf.buffer, 0u,
                                                    std::as_bytes(std::span(compactedPositions)), true);
        } else {
            // dedicated one-time graphics CB never aliases in-flight frame commandBuffers[] (M7.1 zero-waitIdle load)
            vk::raii::CommandBuffer& cmd = frameSync->oneTimeGraphicsCommandBuffer;
            uploadBufferStaged(device.vkdevice, allocator.allocator, device.queueFamilyIndices, cmd,
                               device.graphicsQueue, *compactedPosBuf.buffer,
                               std::as_bytes(std::span(compactedPositions)), 0, "MegaGeomPositionsStaging");
        }
        compactedPositions.clear();
        compactedPositions.shrink_to_fit();

        // 2. Partition clusters into separate Opaque vs AlphaMasked batches so opaque clusters never pay OMM overhead.
        ClasBatch opaqueBatch;
        opaqueBatch.isAlphaMasked = false;
        ClasBatch alphaBatch;
        alphaBatch.isAlphaMasked = true;
        opaqueBatch.buildInfos.reserve(totalMeshlets);
        opaqueBatch.meshletRows.reserve(totalMeshlets);

        const uint32_t defaultMatId =
            input.materialStore != nullptr ? input.materialStore->defaultMaterialId() : kNoneIndex;
        for (size_t p = 0; p < input.modelPrimitives.size(); ++p) {
            const GpuPrimitive& prim = input.modelPrimitives[p];
            uint32_t matFlags = 0u;
            if (p < input.primitiveMaterialFlags.size()) {
                matFlags = input.primitiveMaterialFlags[p];
            } else if (input.materialStore != nullptr) {
                const uint32_t matRow = (prim.materialId == kNoneIndex) ? defaultMatId : prim.materialId;
                matFlags =
                    matRow < input.materialStore->infos.size() ? input.materialStore->infos[matRow].material.flags : 0u;
            }
            bool isAlphaMask = (matFlags & GpuMaterialFlag::AlphaModeMask) != GpuMaterialFlag::AlphaOpaque;
            const bool isDoubleSided = (matFlags & GpuMaterialFlag::DoubleSided) != 0u;

            const PrimitiveOmmData* ommPrim =
                (isAlphaMask && input.ommData != nullptr && p < input.ommData->primitives.size())
                ? &input.ommData->primitives[p]
                : nullptr;
            // Alpha primitives whose OMM resolved to 100% FullyOpaque skip OMM overhead and get FORCE_OPAQUE
            if (ommPrim != nullptr && ommPrim->hasOmm() && ommPrim->micromapArrayAddress == 0 &&
                ommPrim->specialOpaqueCount == ommPrim->triangleCount) {
                isAlphaMask = false;
                ommPrim = nullptr;
            }
            const bool attachOmm =
                isAlphaMask && ommPrim != nullptr && ommPrim->hasOmm() && ommPrim->micromapArrayAddress != 0;

            result.primitiveBlasFlags[p] =
                (isAlphaMask ? GpuPrimitiveBlasFlag::AlphaMask : GpuPrimitiveBlasFlag::Opaque) |
                (isDoubleSided ? GpuPrimitiveBlasFlag::DoubleSided : 0u);

            if (prim.meshletCount == 0u) {
                continue;
            }

            ClasBatch& batch = isAlphaMask ? alphaBatch : opaqueBatch;
            for (uint32_t localM = 0; localM < prim.meshletCount; ++localM) {
                const uint32_t meshletRow = prim.firstMeshlet + localM;
                const GpuMeshletDesc& desc = input.scratchMeshlets[meshletRow];
                if (desc.triangleCount == 0u || desc.vertexCount == 0u) {
                    continue;
                }

                VkClusterAccelerationStructureBuildTriangleClusterInfoNV info{};
                info.clusterID = meshletRow; // model-relative meshlet ID for M2.4 decodeHit / RtClusters parity
                info.clusterFlags = 0u;
                info.triangleCount = desc.triangleCount;
                info.vertexCount = desc.vertexCount;
                info.positionTruncateBitCount = 0u;
                info.indexType = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
                info.opacityMicromapIndexType = 0u;
                info.baseGeometryIndexAndGeometryFlags.geometryIndex = isAlphaMask ? 1u : 0u;
                info.baseGeometryIndexAndGeometryFlags.reserved = 0u;
                info.baseGeometryIndexAndGeometryFlags.geometryFlags =
                    (isAlphaMask ? 0u
                                 : static_cast<uint32_t>(VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV)) |
                    (isDoubleSided
                         ? static_cast<uint32_t>(VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_CULL_DISABLE_BIT_NV)
                         : 0u);
                info.indexBufferStride = 1u;
                info.vertexBufferStride = static_cast<uint16_t>(sizeof(glm::vec3));
                info.indexBuffer = input.meshletTrianglesBaseAddress + desc.triangleOffset;
                info.vertexBuffer =
                    compactedPosBuf.address + static_cast<vk::DeviceSize>(desc.vertexOffset) * sizeof(glm::vec3);

                if (attachOmm && localM < ommPrim->clusterFirstTriangle.size()) {
                    const uint32_t firstTri = ommPrim->clusterFirstTriangle[localM];
                    info.opacityMicromapArray = ommPrim->micromapArrayAddress;
                    info.opacityMicromapIndexBuffer =
                        ommPrim->indexBufferAddress + static_cast<vk::DeviceSize>(firstTri) * ommPrim->indexStride;
                    info.opacityMicromapIndexBufferStride = static_cast<uint16_t>(ommPrim->indexStride);
                    info.opacityMicromapIndexType = (ommPrim->indexStride == sizeof(int16_t))
                        ? VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_16BIT_NV
                        : VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_32BIT_NV;
                    batch.usesOmm = true;
                    ++result.ommAttachedClasCount;
                }

                batch.buildInfos.push_back(info);
                batch.meshletRows.push_back(meshletRow);
                batch.totalVertices += desc.vertexCount;
                batch.totalTriangles += desc.triangleCount;
            }
        }

        const uint32_t builtClasCount =
            static_cast<uint32_t>(opaqueBatch.buildInfos.size() + alphaBatch.buildInfos.size());
        if (builtClasCount == 0u) {
            return result;
        }

        // 3. Step A: Build CLAS batches into transient implicit-destination buffers to measure exact compacted sizes.
        const vk::BuildAccelerationStructureFlagsKHR asBuildFlags =
            vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace |
            vk::BuildAccelerationStructureFlagBitsKHR::eAllowDataAccess;

        TransientBuffer scratchBuf;
        const auto ensureScratch = [&](vk::DeviceSize requiredBytes, std::string_view debugName)
        {
            const vk::DeviceSize alignedBytes = alignUpSize(requiredBytes, scratchAlign);
            if (alignedBytes == 0) {
                return;
            }
            if (scratchBuf.size < alignedBytes) {
                scratchBuf = createDeviceTransient(alignedBytes, vk::BufferUsageFlagBits2::eStorageBuffer, scratchAlign,
                                                   allocator.allocator, device, debugName);
            }
        };

        const auto runClasImplicitBatch = [&](ClasBatch& batch)
        {
            if (batch.buildInfos.empty()) {
                return;
            }
            const uint32_t count = static_cast<uint32_t>(batch.buildInfos.size());
            vk::ClusterAccelerationStructureTriangleClusterInputNV triInput{
                .vertexFormat = vk::Format::eR32G32B32Sfloat,
                .maxGeometryIndexValue = batch.isAlphaMasked ? 1u : 0u,
                .maxClusterUniqueGeometryCount = 1u,
                .maxClusterTriangleCount = kClusterMaxTriangles,
                .maxClusterVertexCount = kClusterMaxVertices,
                .maxTotalTriangleCount = batch.totalTriangles,
                .maxTotalVertexCount = batch.totalVertices,
                .minPositionTruncateBitCount = 0u,
            };
            vk::BuildAccelerationStructureFlagsKHR batchFlags = asBuildFlags;
            if (batch.usesOmm) {
                batchFlags |= vk::BuildAccelerationStructureFlagBitsKHR::eAllowClusterOpacityMicromapsNV;
            }
            vk::ClusterAccelerationStructureInputInfoNV inputInfo{
                .maxAccelerationStructureCount = count,
                .flags = batchFlags,
                .opType = vk::ClusterAccelerationStructureOpTypeNV::eBuildTriangleCluster,
                .opMode = vk::ClusterAccelerationStructureOpModeNV::eImplicitDestinations,
                .opInput = vk::ClusterAccelerationStructureOpInputNV{&triInput},
            };
            const vk::AccelerationStructureBuildSizesInfoKHR sizesInfo =
                device.vkdevice.getClusterAccelerationStructureBuildSizesNV(inputInfo);

            result.clasWorstCaseBytes += sizesInfo.accelerationStructureSize;
            batch.implicitBuffer = createDeviceTransient(
                sizesInfo.accelerationStructureSize, vk::BufferUsageFlagBits2::eAccelerationStructureStorageKHR,
                clasAlign, allocator.allocator, device,
                batch.isAlphaMasked ? "ClasImplicitAlpha" : "ClasImplicitOpaque");
            ensureScratch(sizesInfo.buildScratchSize, "MegaGeomClasScratch");

            const vk::DeviceSize infosBytes =
                static_cast<vk::DeviceSize>(count) * sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
            TransientBuffer srcInfosBuf =
                createHostTransient(infosBytes,
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    false, allocator.allocator, device, "ClasBuildInfos");
            std::memcpy(srcInfosBuf.mapped, batch.buildInfos.data(), static_cast<size_t>(infosBytes));

            TransientBuffer dstAddrsBuf =
                createHostTransient(static_cast<vk::DeviceSize>(count) * sizeof(uint64_t),
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    true, allocator.allocator, device, "ClasImplicitDstAddrs");
            TransientBuffer dstSizesBuf =
                createHostTransient(static_cast<vk::DeviceSize>(count) * sizeof(uint32_t),
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    true, allocator.allocator, device, "ClasImplicitDstSizes");

            const vk::ClusterAccelerationStructureCommandsInfoNV cmdInfo{
                .input = inputInfo,
                .dstImplicitData = batch.implicitBuffer.address,
                .scratchData = scratchBuf.address,
                .dstAddressesArray = {.deviceAddress = dstAddrsBuf.address,
                                      .stride = sizeof(uint64_t),
                                      .size = static_cast<vk::DeviceSize>(count) * sizeof(uint64_t)},
                .dstSizesArray = {.deviceAddress = dstSizesBuf.address,
                                  .stride = sizeof(uint32_t),
                                  .size = static_cast<vk::DeviceSize>(count) * sizeof(uint32_t)},
                .srcInfosArray = {.deviceAddress = srcInfosBuf.address,
                                  .stride = sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
                                  .size = infosBytes},
                .srcInfosCount = 0,
            };

            runOneTimeCmd(
                [&](vk::raii::CommandBuffer& cmd)
                {
                    cmd.buildClusterAccelerationStructureIndirectNV(cmdInfo);
                    recordAsBuildToHostBarrier(cmd);
                });

            batch.builtAddresses.resize(count);
            batch.builtSizes.resize(count);
            std::memcpy(batch.builtAddresses.data(), dstAddrsBuf.mapped, static_cast<size_t>(count) * sizeof(uint64_t));
            std::memcpy(batch.builtSizes.data(), dstSizesBuf.mapped, static_cast<size_t>(count) * sizeof(uint32_t));
        };

        runClasImplicitBatch(opaqueBatch);
        runClasImplicitBatch(alphaBatch);

        // Compacted vertex buffer is no longer needed once CLASes are built
        compactedPosBuf.destroy();

        // 4. Step B: Compute tight compacted offsets and MOVE_OBJECTS into permanent DeviceOnly clasPool.
        std::vector<uint64_t> moveSrcAddresses;
        std::vector<uint64_t> moveDstOffsets;
        std::vector<uint32_t> moveMeshletRows;
        moveSrcAddresses.reserve(builtClasCount);
        moveDstOffsets.reserve(builtClasCount);
        moveMeshletRows.reserve(builtClasCount);

        vk::DeviceSize compactedClasBytes = 0;
        const auto collectForMove = [&](const ClasBatch& batch)
        {
            for (size_t i = 0; i < batch.builtAddresses.size(); ++i) {
                compactedClasBytes = alignUpSize(compactedClasBytes, clasAlign);
                moveSrcAddresses.push_back(batch.builtAddresses[i]);
                moveDstOffsets.push_back(compactedClasBytes);
                moveMeshletRows.push_back(batch.meshletRows[i]);
                compactedClasBytes += batch.builtSizes[i];
            }
        };
        collectForMove(opaqueBatch);
        collectForMove(alphaBatch);
        compactedClasBytes = alignUpSize(std::max<vk::DeviceSize>(compactedClasBytes, clasAlign), clasAlign);

        createBuffer(
            compactedClasBytes,
            vk::BufferUsageFlagBits2::eAccelerationStructureStorageKHR | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
            vk::MemoryPropertyFlagBits::eDeviceLocal, result.clasPool, result.clasMemory, allocator.allocator,
            device.vkdevice, device.queueFamilyIndices, std::format("ClasPool_{}", input.modelName), 0, clasAlign);
        result.clasAddress = device.vkdevice.getBufferAddress({.buffer = *result.clasPool});
        result.clasCompactedBytes = compactedClasBytes;
        tracyResourceAlloc(static_cast<VkBuffer>(*result.clasPool), static_cast<size_t>(compactedClasBytes),
                           kClasPoolTracyName);

        std::vector<vk::DeviceAddress> compactedClasByMeshlet(totalMeshlets, 0);
        std::vector<uint64_t> moveDstAddresses(builtClasCount);
        for (uint32_t i = 0; i < builtClasCount; ++i) {
            const vk::DeviceAddress dstAddr = result.clasAddress + moveDstOffsets[i];
            moveDstAddresses[i] = dstAddr;
            compactedClasByMeshlet[moveMeshletRows[i]] = dstAddr;
        }

        {
            vk::ClusterAccelerationStructureMoveObjectsInputNV moveInput{
                .type = vk::ClusterAccelerationStructureTypeNV::eTriangleCluster,
                .noMoveOverlap = vk::True,
                .maxMovedBytes = compactedClasBytes,
            };
            vk::ClusterAccelerationStructureInputInfoNV moveInfo{
                .maxAccelerationStructureCount = builtClasCount,
                .flags = {},
                .opType = vk::ClusterAccelerationStructureOpTypeNV::eMoveObjects,
                .opMode = vk::ClusterAccelerationStructureOpModeNV::eExplicitDestinations,
                .opInput = vk::ClusterAccelerationStructureOpInputNV{&moveInput},
            };
            const vk::AccelerationStructureBuildSizesInfoKHR moveSizes =
                device.vkdevice.getClusterAccelerationStructureBuildSizesNV(moveInfo);
            ensureScratch(moveSizes.updateScratchSize, "MegaGeomMoveScratch");

            const vk::DeviceSize addrArrayBytes = static_cast<vk::DeviceSize>(builtClasCount) * sizeof(uint64_t);
            TransientBuffer moveSrcBuf =
                createHostTransient(addrArrayBytes,
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    false, allocator.allocator, device, "ClasMoveSrc");
            TransientBuffer moveDstBuf =
                createHostTransient(addrArrayBytes,
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    false, allocator.allocator, device, "ClasMoveDst");
            std::memcpy(moveSrcBuf.mapped, moveSrcAddresses.data(), static_cast<size_t>(addrArrayBytes));
            std::memcpy(moveDstBuf.mapped, moveDstAddresses.data(), static_cast<size_t>(addrArrayBytes));

            const vk::ClusterAccelerationStructureCommandsInfoNV moveCmdInfo{
                .input = moveInfo,
                .dstImplicitData = 0,
                .scratchData = moveSizes.updateScratchSize > 0 ? scratchBuf.address : 0,
                .dstAddressesArray = {.deviceAddress = moveDstBuf.address,
                                      .stride = sizeof(uint64_t),
                                      .size = addrArrayBytes},
                .dstSizesArray = {},
                .srcInfosArray = {.deviceAddress = moveSrcBuf.address,
                                  .stride = sizeof(uint64_t),
                                  .size = addrArrayBytes},
                .srcInfosCount = 0,
            };

            runOneTimeCmd([&](vk::raii::CommandBuffer& cmd)
                          { cmd.buildClusterAccelerationStructureIndirectNV(moveCmdInfo); });
        }

        // Free transient implicit CLAS build buffers immediately
        opaqueBatch.implicitBuffer.destroy();
        alphaBatch.implicitBuffer.destroy();

        result.clasCount = builtClasCount;
        result.opaqueClasCount = static_cast<uint32_t>(opaqueBatch.buildInfos.size());
        result.alphaMaskedClasCount = static_cast<uint32_t>(alphaBatch.buildInfos.size());

        // 5. Step C: Build 1 compact cluster BLAS per non-empty primitive referencing its contiguous CLAS range.
        TransientBuffer clasRefTableBuf =
            createHostTransient(static_cast<vk::DeviceSize>(totalMeshlets) * sizeof(uint64_t),
                                vk::BufferUsageFlagBits2::eStorageBuffer |
                                    vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                false, allocator.allocator, device, "ClasRefTable");
        std::memcpy(clasRefTableBuf.mapped, compactedClasByMeshlet.data(),
                    static_cast<size_t>(totalMeshlets) * sizeof(uint64_t));

        std::vector<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV> blasInfos;
        std::vector<uint32_t> blasPrimIndices;
        blasInfos.reserve(input.modelPrimitives.size());
        blasPrimIndices.reserve(input.modelPrimitives.size());

        uint32_t maxClustersPerBlas = 0;
        uint32_t totalBlasClusterRefs = 0;
        for (size_t p = 0; p < input.modelPrimitives.size(); ++p) {
            const GpuPrimitive& prim = input.modelPrimitives[p];
            if (prim.meshletCount == 0u) {
                continue;
            }
            VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV blasInfo{};
            blasInfo.clusterReferencesCount = prim.meshletCount;
            blasInfo.clusterReferencesStride = sizeof(uint64_t);
            blasInfo.clusterReferences =
                clasRefTableBuf.address + static_cast<vk::DeviceSize>(prim.firstMeshlet) * sizeof(uint64_t);
            blasInfos.push_back(blasInfo);
            blasPrimIndices.push_back(static_cast<uint32_t>(p));
            maxClustersPerBlas = std::max(maxClustersPerBlas, prim.meshletCount);
            totalBlasClusterRefs += prim.meshletCount;
        }

        const uint32_t activeBlasCount = static_cast<uint32_t>(blasInfos.size());
        if (activeBlasCount > 0u) {
            vk::ClusterAccelerationStructureClustersBottomLevelInputNV blasInput{
                .maxTotalClusterCount = totalBlasClusterRefs,
                .maxClusterCountPerAccelerationStructure = maxClustersPerBlas,
            };
            vk::ClusterAccelerationStructureInputInfoNV blasSizeQueryInfo{
                .maxAccelerationStructureCount = activeBlasCount,
                .flags = asBuildFlags,
                .opType = vk::ClusterAccelerationStructureOpTypeNV::eBuildClustersBottomLevel,
                .opMode = vk::ClusterAccelerationStructureOpModeNV::eImplicitDestinations,
                .opInput = vk::ClusterAccelerationStructureOpInputNV{&blasInput},
            };
            const vk::AccelerationStructureBuildSizesInfoKHR blasWorstSizes =
                device.vkdevice.getClusterAccelerationStructureBuildSizesNV(blasSizeQueryInfo);
            result.blasWorstCaseBytes = blasWorstSizes.accelerationStructureSize;

            vk::ClusterAccelerationStructureInputInfoNV blasComputeInfo = blasSizeQueryInfo;
            blasComputeInfo.opMode = vk::ClusterAccelerationStructureOpModeNV::eComputeSizes;
            const vk::AccelerationStructureBuildSizesInfoKHR blasComputeSizes =
                device.vkdevice.getClusterAccelerationStructureBuildSizesNV(blasComputeInfo);

            vk::ClusterAccelerationStructureInputInfoNV blasExplicitInfo = blasSizeQueryInfo;
            blasExplicitInfo.opMode = vk::ClusterAccelerationStructureOpModeNV::eExplicitDestinations;
            const vk::AccelerationStructureBuildSizesInfoKHR blasExplicitSizes =
                device.vkdevice.getClusterAccelerationStructureBuildSizesNV(blasExplicitInfo);

            // Workaround (M2 §4, driver 621.01): eBuildClustersBottomLevel can overrun buildScratchSize by 144 B;
            // pad transient BLAS scratch by max(64 KiB, blasScratchBytes / 16) aligned to scratchAlign (0 persistent
            // VRAM).
            const vk::DeviceSize rawBlasScratch =
                std::max({blasWorstSizes.buildScratchSize, blasComputeSizes.buildScratchSize,
                          blasExplicitSizes.buildScratchSize});
            const vk::DeviceSize scratchPad =
                alignUpSize(std::max<vk::DeviceSize>(64u * 1024u, rawBlasScratch / 16u), scratchAlign);
            ensureScratch(rawBlasScratch + scratchPad, "MegaGeomBlasScratch");

            const vk::DeviceSize blasInfosBytes = static_cast<vk::DeviceSize>(activeBlasCount) *
                sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
            TransientBuffer blasSrcBuf =
                createHostTransient(blasInfosBytes,
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    false, allocator.allocator, device, "BlasBuildInfos");
            std::memcpy(blasSrcBuf.mapped, blasInfos.data(), static_cast<size_t>(blasInfosBytes));

            TransientBuffer blasSizesBuf =
                createHostTransient(static_cast<vk::DeviceSize>(activeBlasCount) * sizeof(uint32_t),
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    true, allocator.allocator, device, "BlasSizes");

            // Compute exact per-primitive BLAS sizes
            const vk::ClusterAccelerationStructureCommandsInfoNV blasComputeCmd{
                .input = blasComputeInfo,
                .dstImplicitData = 0,
                .scratchData = scratchBuf.address,
                .dstAddressesArray = {},
                .dstSizesArray = {.deviceAddress = blasSizesBuf.address,
                                  .stride = sizeof(uint32_t),
                                  .size = static_cast<vk::DeviceSize>(activeBlasCount) * sizeof(uint32_t)},
                .srcInfosArray = {.deviceAddress = blasSrcBuf.address,
                                  .stride = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
                                  .size = blasInfosBytes},
                .srcInfosCount = 0,
            };
            runOneTimeCmd(
                [&](vk::raii::CommandBuffer& cmd)
                {
                    cmd.buildClusterAccelerationStructureIndirectNV(blasComputeCmd);
                    recordAsBuildToHostBarrier(cmd);
                });

            const auto* blasSizesPtr = static_cast<const uint32_t*>(blasSizesBuf.mapped);
            std::vector<vk::DeviceSize> blasOffsets(activeBlasCount);
            vk::DeviceSize compactedBlasBytes = 0;
            for (uint32_t i = 0; i < activeBlasCount; ++i) {
                compactedBlasBytes = alignUpSize(compactedBlasBytes, blasAlign);
                blasOffsets[i] = compactedBlasBytes;
                compactedBlasBytes += blasSizesPtr[i];
            }
            compactedBlasBytes = alignUpSize(std::max<vk::DeviceSize>(compactedBlasBytes, blasAlign), blasAlign);

            createBuffer(compactedBlasBytes,
                         vk::BufferUsageFlagBits2::eAccelerationStructureStorageKHR |
                             vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                         vk::MemoryPropertyFlagBits::eDeviceLocal, result.blasPool, result.blasMemory,
                         allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("BlasPool_{}", input.modelName), 0, blasAlign);
            result.blasAddress = device.vkdevice.getBufferAddress({.buffer = *result.blasPool});
            result.blasCompactedBytes = compactedBlasBytes;
            tracyResourceAlloc(static_cast<VkBuffer>(*result.blasPool), static_cast<size_t>(compactedBlasBytes),
                               kBlasPoolTracyName);

            TransientBuffer blasDstAddrsBuf =
                createHostTransient(static_cast<vk::DeviceSize>(activeBlasCount) * sizeof(uint64_t),
                                    vk::BufferUsageFlagBits2::eStorageBuffer |
                                        vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR,
                                    false, allocator.allocator, device, "BlasDstAddrs");
            auto* blasDstPtr = static_cast<uint64_t*>(blasDstAddrsBuf.mapped);
            for (uint32_t i = 0; i < activeBlasCount; ++i) {
                const vk::DeviceAddress addr = result.blasAddress + blasOffsets[i];
                blasDstPtr[i] = addr;
                result.primitiveBlasAddresses[blasPrimIndices[i]] = addr;
            }

            const vk::ClusterAccelerationStructureCommandsInfoNV blasBuildCmd{
                .input = blasExplicitInfo,
                .dstImplicitData = 0,
                .scratchData = scratchBuf.address,
                .dstAddressesArray = {.deviceAddress = blasDstAddrsBuf.address,
                                      .stride = sizeof(uint64_t),
                                      .size = static_cast<vk::DeviceSize>(activeBlasCount) * sizeof(uint64_t)},
                .dstSizesArray = {.deviceAddress = blasSizesBuf.address,
                                  .stride = sizeof(uint32_t),
                                  .size = static_cast<vk::DeviceSize>(activeBlasCount) * sizeof(uint32_t)},
                .srcInfosArray = {.deviceAddress = blasSrcBuf.address,
                                  .stride = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
                                  .size = blasInfosBytes},
                .srcInfosCount = 0,
            };
            runOneTimeCmd(
                [&](vk::raii::CommandBuffer& cmd)
                {
                    cmd.buildClusterAccelerationStructureIndirectNV(blasBuildCmd);
                    const vk::MemoryBarrier2 publishAs{
                        .srcStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                        .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
                        .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                        .dstAccessMask = vk::AccessFlagBits2::eMemoryRead,
                    };
                    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &publishAs});
                });
            result.blasCount = activeBlasCount;
        }

        const double ratio = result.clasCompactedBytes > 0
            ? static_cast<double>(result.clasWorstCaseBytes) / static_cast<double>(result.clasCompactedBytes)
            : 1.0;
        logInfo(
            std::format("MegaGeometry '{}': {} CLAS (opaque={}, alpha={}, omm={}) worst {} -> compacted {} ({:.2f}x) | "
                        "{} BLAS compacted {}",
                        input.modelName, result.clasCount, result.opaqueClasCount, result.alphaMaskedClasCount,
                        result.ommAttachedClasCount, formatMiB(result.clasWorstCaseBytes),
                        formatMiB(result.clasCompactedBytes), ratio, result.blasCount,
                        formatMiB(result.blasCompactedBytes)),
            "MegaGeometry");
        return result;
    }
} // namespace

ModelMegaGeometry buildModelMegaGeometry(const Device& device, const VkAllocator& allocator, FrameSync& frameSync,
                                         const ModelMegaGeometryInput& input)
{
    return buildModelMegaGeometryImpl(device, allocator, &frameSync, nullptr, input);
}

ModelMegaGeometry buildModelMegaGeometry(const Device& device, const VkAllocator& allocator,
                                         RebarUploadRing& uploadRing, const ModelMegaGeometryInput& input)
{
    return buildModelMegaGeometryImpl(device, allocator, nullptr, &uploadRing, input);
}
