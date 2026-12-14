set(CORE_SOURCES
    asset_cache.cpp
    asset_streamer.cpp
    assets_loader.cpp
    geometry_store.cpp
    pbr.cpp
    texture_manager.cpp
    vk_descriptors.cpp
    vk_device.cpp
    vk_asset_buffers.cpp
    vk_frame_data.cpp
    vk_frame_sync.cpp
    vk_retire_queue.cpp
    vk_swapchain.cpp
    vk_upload_ring.cpp
    object_storage.cpp
    ../rt/vk_mega_geometry.cpp
    ../rt/vk_omm.cpp
)

find_package(Threads REQUIRED)

add_library(engine_core SHARED ${CORE_SOURCES})
target_compile_definitions(engine_core PRIVATE ENGINE_LOG_DLL=\"core\")
target_link_libraries(engine_core
    PUBLIC engine_build_config engine_util ThirdParty::all engine::ktx2_encoder Threads::Threads
    PRIVATE ThirdParty::omm ThirdParty::gdeflate
)
target_precompile_headers(engine_core REUSE_FROM engine_pch)