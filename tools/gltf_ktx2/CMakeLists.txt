# Shared KTX2 BC7/BC5 encoder static library (used by gltf_ktx2 offline CLI and engine_core runtime cache).
add_library(ktx2_encoder STATIC ktx2_encoder.cpp ktx2_encoder.hpp)
target_compile_features(ktx2_encoder PUBLIC cxx_std_23)
target_include_directories(ktx2_encoder
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_SOURCE_DIR}/src" "${Vulkan_INCLUDE_DIR}"
)
target_link_libraries(ktx2_encoder PUBLIC ThirdParty::ktx)
set_target_properties(ktx2_encoder PROPERTIES POSITION_INDEPENDENT_CODE ON SKIP_PRECOMPILE_HEADERS ON)
add_library(engine::ktx2_encoder ALIAS ktx2_encoder)

# gltf_ktx2: converts the PNG/JPG images a .gltf references to BC7/BC5 KTX2 and writes a copy of the
# .gltf that points at them (see main.cpp). Uses the shared ktx2_encoder helper.
add_executable(gltf_ktx2 main.cpp)
target_compile_features(gltf_ktx2 PRIVATE cxx_std_23)
# vulkan_core.h only for VkFormat values; no Vulkan loader link
# src only for the header-only slot color-space rules shared with the engine loader
target_include_directories(gltf_ktx2 PRIVATE "${CMAKE_SOURCE_DIR}/ThirdParty" "${CMAKE_SOURCE_DIR}/src" "${Vulkan_INCLUDE_DIR}")
target_link_libraries(gltf_ktx2 PRIVATE engine::ktx2_encoder ThirdParty::ktx)

# libktx is a DLL/.so; put it next to the tool so it runs from the build dir
get_target_property(_ktxType ktx TYPE)
if (_ktxType STREQUAL "SHARED_LIBRARY")
    add_custom_command(TARGET gltf_ktx2 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:ktx> $<TARGET_FILE_DIR:gltf_ktx2>
        COMMENT "Copying libktx for gltf_ktx2...")
endif ()
