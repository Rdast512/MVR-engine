# ThirdParty/CMakeLists.txt
include(FetchContent)

# Shared git clones under ThirdParty/_deps/src (survive cache wipes, not forked
# per Debug/Release). Configure/build trees live in the binary dir so two
# presets can configure at once without clobbering CMake caches.
set(ENGINE_TP_SRC "${CMAKE_CURRENT_LIST_DIR}/_deps/src")
set(ENGINE_TP_BIN "${CMAKE_BINARY_DIR}/_deps")
message(STATUS "FetchContent sources: ${ENGINE_TP_SRC}")
message(STATUS "FetchContent builds:  ${ENGINE_TP_BIN}")

macro(engine_fetch_declare name)
    FetchContent_Declare(${name}
            ${ARGN}
            SOURCE_DIR "${ENGINE_TP_SRC}/${name}"
            BINARY_DIR "${ENGINE_TP_BIN}/${name}-build"
            SUBBUILD_DIR "${ENGINE_TP_BIN}/${name}-subbuild"
    )
endmacro()

# Optimization: Disable C++ Module scanning for third-party libs
# They don't use modules yet, so scanning them is wasted time.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# ------------------------------------------------------------------------------
# Vulkan SDK (found via VULKAN_SDK env var)
# ------------------------------------------------------------------------------
if (NOT DEFINED ENV{VULKAN_SDK})
    message(FATAL_ERROR "Environment variable VULKAN_SDK must point to your Vulkan SDK root.")
endif ()

set(VULKAN_SDK_ROOT "$ENV{VULKAN_SDK}")
set(Vulkan_INCLUDE_DIR "${VULKAN_SDK_ROOT}/include" CACHE PATH "Vulkan Include Path" FORCE)

list(APPEND CMAKE_PREFIX_PATH
        "${VULKAN_SDK_ROOT}"
        "${VULKAN_SDK_ROOT}/lib/cmake"
        "${VULKAN_SDK_ROOT}/Lib/cmake"
        "${VULKAN_SDK_ROOT}/lib/cmake/Vulkan"
        "${VULKAN_SDK_ROOT}/Lib/cmake/Vulkan"
)

find_library(Vulkan_LIBRARY
        NAMES vulkan libvulkan
        PATHS "${VULKAN_SDK_ROOT}/lib"
        NO_DEFAULT_PATH
        NO_CMAKE_FIND_ROOT_PATH
)
find_package(Vulkan REQUIRED)

message(STATUS "-------------------------------------------------------------")
message(STATUS "Vulkan SDK Configuration:")
message(STATUS "  Vulkan SDK Root:    ${VULKAN_SDK_ROOT}")
message(STATUS "  Vulkan Include:     ${Vulkan_INCLUDE_DIR}")
message(STATUS "  Vulkan Library:     ${Vulkan_LIBRARY}")
message(STATUS "-------------------------------------------------------------")

set(VULKAN_COMPILE_DEFS
        VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
        VULKAN_HPP_NO_STRUCT_CONSTRUCTORS=1
        VULKAN_HPP_NO_STD_MODULE=1
        VULKAN_HPP_NO_MODULE=1
)

message(STATUS "Using Vulkan headers (modules disabled)")
add_library(VulkanCppModule INTERFACE)
target_compile_definitions(VulkanCppModule INTERFACE ${VULKAN_COMPILE_DEFS})
target_include_directories(VulkanCppModule INTERFACE "${Vulkan_INCLUDE_DIR}")
target_link_libraries(VulkanCppModule INTERFACE Vulkan::Vulkan)

add_library(Vulkan::cppm ALIAS VulkanCppModule)

# ------------------------------------------------------------------------------
# Vulkan Memory Allocator (from Vulkan SDK)
# ------------------------------------------------------------------------------
set(VMA_HEADER_PATH "${VULKAN_SDK_ROOT}/include/vma/vk_mem_alloc.h")
if (NOT EXISTS "${VMA_HEADER_PATH}")
    message(FATAL_ERROR "VMA header not found at ${VMA_HEADER_PATH}. Ensure Vulkan SDK includes VMA.")
endif ()

message(STATUS "Using VMA from Vulkan SDK: ${VMA_HEADER_PATH}")
add_library(VulkanMemoryAllocator INTERFACE)
target_include_directories(VulkanMemoryAllocator INTERFACE "${VULKAN_SDK_ROOT}/include")
target_link_libraries(VulkanMemoryAllocator INTERFACE Vulkan::Vulkan)

# ------------------------------------------------------------------------------
# 1. Slang (Manual Download & Extract)
# ------------------------------------------------------------------------------
set(SLANG_TAG "v2026.22.1")
string(REGEX REPLACE "^v" "" SLANG_VERSION "${SLANG_TAG}")
set(SLANG_RELEASE_URL "https://github.com/shader-slang/slang/releases/download")

if (WIN32)
    set(SLANG_OS_NAME "win")
    set(SLANG_ARTIFACT_NAME "slang-${SLANG_VERSION}-windows-x86_64.zip")
    set(SLANG_ARTIFACT_SHA256 "e72344f7b0323cec8b039c534caaf4680e7ba629489fc796ea4c7f7adb7deb68")
elseif (UNIX AND NOT APPLE)
    set(SLANG_OS_NAME "linux")
    set(SLANG_ARTIFACT_NAME "slang-${SLANG_VERSION}-linux-x86_64.zip")
    set(SLANG_ARTIFACT_SHA256 "460c7ca4eae2b7c08e56bed2c8e35ffc539c60d8501d241536412d726b2b7f98")
else ()
    message(FATAL_ERROR "Unsupported OS for Slang.")
endif ()

set(SLANG_DOWNLOAD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/slang_download")
set(SLANG_EXTRACT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Slang-${SLANG_OS_NAME}")
set(SLANG_DOWNLOAD_URL "${SLANG_RELEASE_URL}/${SLANG_TAG}/${SLANG_ARTIFACT_NAME}")

if (NOT EXISTS "${SLANG_EXTRACT_DIR}/README.md")
    message(STATUS "Downloading Slang from ${SLANG_DOWNLOAD_URL}")
    file(DOWNLOAD ${SLANG_DOWNLOAD_URL} "${SLANG_DOWNLOAD_DIR}/${SLANG_ARTIFACT_NAME}"
            EXPECTED_HASH SHA256=${SLANG_ARTIFACT_SHA256} SHOW_PROGRESS STATUS download_status)
    list(GET download_status 0 error_code)

    if (NOT error_code EQUAL 0)
        list(GET download_status 1 error_msg)
        message(FATAL_ERROR "Failed to download Slang: ${error_msg}")
    endif ()

    message(STATUS "Extracting Slang to ${SLANG_EXTRACT_DIR}...")
    file(ARCHIVE_EXTRACT INPUT "${SLANG_DOWNLOAD_DIR}/${SLANG_ARTIFACT_NAME}" DESTINATION "${SLANG_EXTRACT_DIR}")
    file(REMOVE_RECURSE "${SLANG_DOWNLOAD_DIR}")
endif ()

# ==============================================================================
# FetchContent — Options set BEFORE declare/populate so they are visible
# when CMake configures each sub-project during MakeAvailable.
# ==============================================================================

# --- SDL3 ---
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SDL_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
set(SDL_VULKAN ON CACHE BOOL "" FORCE)
if (UNIX AND NOT APPLE)
    set(SDL_WAYLAND ON CACHE BOOL "" FORCE)
    set(SDL_X11 ON CACHE BOOL "" FORCE)
endif ()

# --- fmt ---
set(FMT_SHARED ON CACHE BOOL "" FORCE)
set(FMT_DOC OFF CACHE BOOL "" FORCE)
set(FMT_TEST OFF CACHE BOOL "" FORCE)

# --- spdlog ---
set(SPDLOG_BUILD_SHARED ON CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_PIC ON CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SPDLOG_FMT_EXTERNAL ON CACHE BOOL "" FORCE)

# --- Taskflow ---
set(TF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TF_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TF_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(TF_BUILD_PROFILER OFF CACHE BOOL "" FORCE)


# --- KTX-Software (lib only) ---
set(KTX_FEATURE_TESTS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TOOLS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_DOC OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_JNI OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_PY OFF CACHE BOOL "" FORCE)
set(BASISU_SUPPORT_SSE OFF CACHE BOOL "" FORCE)
set(LIBKTX_FEATURE_VK_UPLOAD ON CACHE BOOL "" FORCE)
set(LIBKTX_FEATURE_GL_UPLOAD OFF CACHE BOOL "" FORCE)

# --- mimalloc ---
# Shared only: static mimalloc copied into each engine_*.dll is a separate heap.
set(MI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MI_BUILD_OBJECT OFF CACHE BOOL "" FORCE)
set(MI_BUILD_STATIC OFF CACHE BOOL "" FORCE)
set(MI_BUILD_SHARED ON CACHE BOOL "" FORCE)
set(MI_OVERRIDE ${ENGINE_USE_MIMALLOC} CACHE BOOL "" FORCE)
# C build emits a weak _ZSt15get_new_handlerv stub; ThinLTO + static libc++
# promotes it to a strong duplicate of std::get_new_handler().
set(MI_USE_CXX ON CACHE BOOL "" FORCE)
# MSVC /MD IAT hook; clang64 gnu target uses --wrap + new-delete instead.
set(MI_WIN_REDIRECT OFF CACHE BOOL "" FORCE)
# ASan Debug: mimalloc poisons via the ASan interface. Other configs: raw override.
if (ENABLE_SANITIZERS AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(MI_TRACK_ASAN ON CACHE BOOL "" FORCE)
else ()
        set(MI_TRACK_ASAN OFF CACHE BOOL "" FORCE)
endif ()

# --- meshoptimizer ---
set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(MESHOPT_INSTALL OFF CACHE BOOL "" FORCE) # TODO explore this

# ==============================================================================
# FetchContent Declares — ALL declared before MakeAvailable so CMake can
# resolve them as a batch and avoid redundant network/disk operations.
# ==============================================================================

# 2. GLM (Header Only)
engine_fetch_declare(glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG 1.0.3
        GIT_SHALLOW TRUE
)

# 3. SDL3
engine_fetch_declare(SDL3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
        GIT_TAG release-3.4.16
        GIT_SHALLOW TRUE
)

# 4. fmt — populated before spdlog so TARGET fmt::fmt exists (SPDLOG_FMT_EXTERNAL)
engine_fetch_declare(fmt
        GIT_REPOSITORY https://github.com/fmtlib/fmt.git
        GIT_TAG 12.2.0
        GIT_SHALLOW TRUE
)

# 5. spdlog
engine_fetch_declare(spdlog
        GIT_REPOSITORY https://github.com/gabime/spdlog.git
        GIT_TAG v1.17.0
        GIT_SHALLOW TRUE
)

# 7. ImGui (sources only; we add_library ourselves).
# SOURCE_SUBDIR skips imgui's own CMakeLists (v1.92+) which would clash with
# our static imgui target. Feature toggle is Constants.h ENGINE_ENABLE_IMGUI.
engine_fetch_declare(ImGui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.92.9b
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR skip-add-subdirectory
)

# 8. Taskflow
engine_fetch_declare(taskflow
        GIT_REPOSITORY https://github.com/taskflow/taskflow.git
        GIT_TAG v4.1.0
        GIT_SHALLOW TRUE
)

# 11. KTX-Software (library only)
engine_fetch_declare(KTXSoftware
        GIT_REPOSITORY https://github.com/KhronosGroup/KTX-Software.git
        GIT_TAG v4.4.2
        GIT_SHALLOW TRUE
)

# 12. mimalloc
engine_fetch_declare(mimalloc
        GIT_REPOSITORY https://github.com/microsoft/mimalloc.git
        GIT_TAG v3.5.3
        GIT_SHALLOW TRUE
)

# 14. meshoptimizer (mesh optimization / clustering for GPU-driven rendering)
engine_fetch_declare(meshoptimizer
        GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
        GIT_TAG v1.3
        GIT_SHALLOW TRUE
)

# RTX SDKs are pinned by commit (main); GIT_SHALLOW needs a branch or tag, so full clones

# 15. RTXDI (ReSTIR DI host lib + HLSL headers)
engine_fetch_declare(rtxdi
        GIT_REPOSITORY https://github.com/NVIDIA-RTX/RTXDI-Library.git
        GIT_TAG b67f61cd0bfa6792acbf5429bb29a68ee5cdd808 # 3.2
)

# 16. SHaRC (header-only HLSL spatial hash radiance cache, M8.4)
engine_fetch_declare(sharc
        GIT_REPOSITORY https://github.com/NVIDIA-RTX/SHARC.git
        GIT_TAG 4e21b585c33c83d723ca9a1e11bbb1090d145793 # v1.8.3
        SOURCE_SUBDIR skip-add-subdirectory
)

# 17. OMM SDK. Root CMake pulls donut/ShaderMake/its own glm; only omm-lib deps are fetched
engine_fetch_declare(omm
        GIT_REPOSITORY https://github.com/NVIDIA-RTX/OMM.git
        GIT_TAG 9abacd0f187d0efca491946a29ba7df8c5345264
        GIT_SUBMODULES external/lz4 external/xxHash external/stb
        SOURCE_SUBDIR skip-add-subdirectory
)

set(_tp_rtx_names rtxdi sharc omm nrd)

# NRD (NVIDIA Real-Time Denoisers v4.17.3, RELAX SPIR-V)
engine_fetch_declare(nrd
        GIT_REPOSITORY https://github.com/NVIDIA-RTX/NRD.git
        GIT_TAG 792eff196afdd350fd9c3f862119017ccb438a0e # v4.17.3
        SOURCE_SUBDIR skip-add-subdirectory
)

# 19. bcdec: header-only BC decoder for the OMM bake's BC7 alpha; its CMake builds only a test
engine_fetch_declare(bcdec
        GIT_REPOSITORY https://github.com/iOrange/bcdec.git
        GIT_TAG 80859ed3b7afb1c527a2a99d70c61457bea72d0c
        SOURCE_SUBDIR skip-add-subdirectory
)

# 18. NRC: prebuilt x64 Windows binaries only (git-lfs, ~230 MB)
if (WIN32)
    engine_fetch_declare(nrc
            GIT_REPOSITORY https://github.com/NVIDIA-RTX/NRC.git
            GIT_TAG 7de30e4eb2a1a27118eb9a6acf5f715d757240c0
            SOURCE_SUBDIR skip-add-subdirectory
    )
    list(APPEND _tp_rtx_names nrc)
endif ()

# fmt before spdlog: spdlog's CMake uses TARGET fmt::fmt when SPDLOG_FMT_EXTERNAL=ON.
set(_tp_fetch_names glm SDL3 fmt spdlog ImGui taskflow KTXSoftware mimalloc meshoptimizer bcdec ${_tp_rtx_names})
message(STATUS "Fetching ThirdParty dependencies: ${_tp_fetch_names}")
FetchContent_MakeAvailable(${_tp_fetch_names})

# SDL3-shared passes -Wl,--no-undefined. Instrumented objects reference ASan/UBSan
# helpers that live in the runtime DSO loaded by the executable; Clang links only
# libclang_rt.asan_static into shared libraries. --no-undefined then fails the link
# (undefined __asan_report_* / __ubsan_handle_*). -z undefs is applied after that
# flag and disables the check for Debug, the only config that gets -fsanitize.
if (UNIX AND NOT APPLE AND ENABLE_SANITIZERS AND TARGET SDL3-shared)
    target_link_options(SDL3-shared PRIVATE "$<$<CONFIG:Debug>:-Wl,-z,undefs>")
endif ()



if (TARGET ktx)
        add_library(ThirdParty::ktx ALIAS ktx)
elseif (TARGET KTX::ktx)
        add_library(ThirdParty::ktx ALIAS KTX::ktx)
else ()
        message(FATAL_ERROR "KTX target not found after FetchContent_MakeAvailable(KTXSoftware).")
endif ()

if (NOT TARGET mimalloc)
        message(FATAL_ERROR "mimalloc shared target not found after FetchContent_MakeAvailable(mimalloc).")
endif ()
set_target_properties(mimalloc PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
foreach (_miCfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(mimalloc PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY_${_miCfg} ${CMAKE_BINARY_DIR}
                LIBRARY_OUTPUT_DIRECTORY_${_miCfg} ${CMAKE_BINARY_DIR}
                ARCHIVE_OUTPUT_DIRECTORY_${_miCfg} ${CMAKE_BINARY_DIR}
        )
endforeach ()
# clang64 is UCRT, but mimalloc defines MI_MINGW_UCRT64 only for MSYSTEM=UCRT64.
# Without it, __MINGW32__ keeps the msvcrt constructor and the TLS callback.
# Both call _mi_auto_process_init; the second asserts mi_out_default == NULL.
if (WIN32 AND NOT "$ENV{MSYSTEM}" STREQUAL "UCRT64")
        include(CheckCSourceCompiles)
        set(CMAKE_REQUIRED_QUIET ON)
        check_c_source_compiles([[
#include <_mingw.h>
#ifndef _UCRT
#error not ucrt
#endif
int main(void) { return 0; }
]] ENGINE_MIMALLOC_UCRT)
        unset(CMAKE_REQUIRED_QUIET)
        if (ENGINE_MIMALLOC_UCRT)
                target_compile_definitions(mimalloc PRIVATE MI_MINGW_UCRT64=1)
                message(STATUS "mimalloc: MI_MINGW_UCRT64 (MSYSTEM='$ENV{MSYSTEM}')")
        endif ()
endif ()
add_library(ThirdParty::mimalloc ALIAS mimalloc)
message(STATUS "mimalloc: shared override MI_TRACK_ASAN=${MI_TRACK_ASAN}")

if (TARGET meshoptimizer)
        # Static meshoptimizer is linked into shared engine modules — need PIC.
        set_target_properties(meshoptimizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
        add_library(ThirdParty::meshoptimizer ALIAS meshoptimizer)
else ()
        message(FATAL_ERROR "meshoptimizer target not found after FetchContent_MakeAvailable(meshoptimizer).")
endif ()

# --- RTXDI ---
set_target_properties(Rtxdi PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(ThirdParty::rtxdi ALIAS Rtxdi)

# --- OMM: CPU baker only ---
# xxHash's min version predates CMP0077; without NEW its option() ignores the overrides below
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
block()
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_STATIC_LIBS ON)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set(LZ4_BUILD_CLI OFF)
        set(LZ4_BUILD_LEGACY_LZ4C OFF)
        set(XXHASH_BUILD_XXHSUM OFF)
        add_subdirectory("${omm_SOURCE_DIR}/external/lz4/build/cmake" "${ENGINE_TP_BIN}/omm-lz4" EXCLUDE_FROM_ALL)
        add_subdirectory("${omm_SOURCE_DIR}/external/xxHash/build/cmake" "${ENGINE_TP_BIN}/omm-xxhash"
                EXCLUDE_FROM_ALL)
        add_library(stb_lib INTERFACE)
        target_include_directories(stb_lib INTERFACE "${omm_SOURCE_DIR}/external/stb")

        # normally set by the skipped OMM root project
        set(OMM_LIB_TARGET_NAME omm-lib)
        set(OMM_PROJECT_FOLDER "Libraries")
        file(STRINGS "${omm_SOURCE_DIR}/libraries/omm-lib/src/version.h" _ommVersion
                REGEX "#define VERSION_(MAJOR|MINOR|BUILD) ")
        string(REGEX REPLACE ".*MAJOR ([0-9]+).*MINOR ([0-9]+).*BUILD ([0-9]+).*" "\\1.\\2.\\3"
                PROJECT_VERSION "${_ommVersion}")
        # shared: omm-lib compiles its own stb impl, which would clash with ThirdPartyImpl if static
        set(OMM_STATIC_LIBRARY OFF)
        set(OMM_ENABLE_OPENMP OFF)
        set(OMM_ENABLE_PRECOMPILED_SHADERS_DXIL OFF)
        set(OMM_ENABLE_PRECOMPILED_SHADERS_SPIRV OFF)
        set(OMM_LIB_INSTALL OFF)
        # non-empty, or upstream evaluates `if (NOT STREQUAL "")`; overridden below
        set(OMM_OUTPUT_BIN_PATH "${CMAKE_BINARY_DIR}")
        add_subdirectory("${omm_SOURCE_DIR}/libraries/omm-lib" "${ENGINE_TP_BIN}/omm-lib")
        # version-info resource only; llvm-rc rejects its UTF-8 copyright sign
        set_source_files_properties("${omm_SOURCE_DIR}/libraries/omm-lib/src/bake.rc"
                DIRECTORY "${omm_SOURCE_DIR}/libraries/omm-lib"
                PROPERTIES HEADER_FILE_ONLY ON)
endblock()
set_target_properties(omm-lib PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
add_library(ThirdParty::omm ALIAS omm-lib)

# --- NRD (RELAX SPIR-V denoiser) ---
block()
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_STATIC_LIBS ON)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
        set(NRD_NRI OFF CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_DXIL_SHADERS OFF CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_DXBC_SHADERS OFF CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_SPIRV_SHADERS ON CACHE BOOL "" FORCE)
        set(NRD_SUPPORTS_VIEWPORT_OFFSET OFF CACHE BOOL "" FORCE)
        set(NRD_SUPPORTS_CHECKERBOARD OFF CACHE BOOL "" FORCE)
        # RGBA16_SNORM (can be used with RGBA16_SFLOAT without 101010A2 oct-packing errors)
        set(NRD_NORMAL_ENCODING "4" CACHE STRING "" FORCE)
        set(NRD_ROUGHNESS_ENCODING "1" CACHE STRING "" FORCE)
        set(SHADERMAKE_FIND_FXC OFF CACHE BOOL "" FORCE)
        set(SHADERMAKE_FIND_DXC OFF CACHE BOOL "" FORCE)
        set(SHADERMAKE_FIND_DXC_VK OFF CACHE BOOL "" FORCE)
        set(SHADERMAKE_DXC_VK_PATH "${VULKAN_SDK_ROOT}/Bin/dxc.exe" CACHE STRING "" FORCE)
        set(SHADERMAKE_DXC_PATH "${VULKAN_SDK_ROOT}/Bin/dxc.exe" CACHE STRING "" FORCE)
        set(NRD_SHADERS_PATH "${ENGINE_TP_BIN}/nrd-shaders" CACHE STRING "" FORCE)
        set(DXC_SPIRV_PATH "${VULKAN_SDK_ROOT}/Bin/dxc.exe" CACHE STRING "" FORCE)
        # Build ShaderMake in-tree (rather than ExternalProject_Add) so toolchain flags & headers apply cleanly
        set(SHADERMAKE_TOOL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${nrd_SOURCE_DIR}" "${ENGINE_TP_BIN}/nrd" EXCLUDE_FROM_ALL)
        if (TARGET ShaderMake)
                # ShaderMake v18f5a344 calls std::unique without <algorithm> under libc++ 23
                target_compile_options(ShaderMake PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-include algorithm>)
                set_target_properties(ShaderMake PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY "${ENGINE_TP_BIN}/shadermake"
                )
        endif ()
        if (TARGET NRD)
                set_target_properties(NRD PROPERTIES
                        POSITION_INDEPENDENT_CODE ON
                        ARCHIVE_OUTPUT_DIRECTORY "${ENGINE_TP_BIN}/nrd"
                        LIBRARY_OUTPUT_DIRECTORY "${ENGINE_TP_BIN}/nrd"
                )
        endif ()
        if (TARGET MathLib)
                set_target_properties(MathLib PROPERTIES POSITION_INDEPENDENT_CODE ON)
        endif ()
endblock()
add_library(ThirdParty::nrd ALIAS NRD)

# --- bcdec: BCDEC_IMPLEMENTATION lives in its one user (src/core/omm_baker.cpp), not in ThirdParty::all ---
add_library(bcdec INTERFACE)
target_include_directories(bcdec INTERFACE "${bcdec_SOURCE_DIR}")
add_library(ThirdParty::bcdec ALIAS bcdec)

# --- NRC: Lib exports MSVC-mangled C++ the windows-gnu/libc++ toolchain cannot link ---
# NrcLibrary binds NRC_Vulkan.dll at runtime instead
if (WIN32)
        add_library(nrc INTERFACE)
        target_include_directories(nrc SYSTEM INTERFACE "${nrc_SOURCE_DIR}/Include")
        add_library(ThirdParty::nrc ALIAS nrc)
        # nvrtc is delay-loaded and cudart loaded by name: both must sit next to the exe
        file(GLOB _nrcDlls "${nrc_SOURCE_DIR}/Bin/x64/*.dll")
        list(FILTER _nrcDlls EXCLUDE REGEX "NRC_D3D12\\.dll$")
        set(ENGINE_NRC_RUNTIME_DLLS ${_nrcDlls} PARENT_SCOPE)
endif ()

# --- DLSS SDK (NGX): SR, RR (dlssd), FG (dlssg) ---
# repo carries every platform's binaries (>1 GB); only Windows x64 files are fetched.
# commit-pinned raw URLs are immutable, so no per-file hash
if (WIN32)
        set(DLSS_COMMIT 9981c6350dc58c0ce21f024fd65e31e851c31689) # v310.9.16
        set(DLSS_DIR "${ENGINE_TP_SRC}/dlss/${DLSS_COMMIT}")
        set(_dlssLib "lib/Windows_x86_64/x64/nvsdk_ngx_d.lib")
        set(_dlssRuntimeDlls
                lib/Windows_x86_64/rel/nvngx_dlss.dll
                lib/Windows_x86_64/rel/nvngx_dlssd.dll
                lib/Windows_x86_64/rel/nvngx_dlssg.dll
        )
        set(_dlssFiles ${_dlssLib} ${_dlssRuntimeDlls})
        foreach (_header
                nvsdk_ngx.h nvsdk_ngx_defs.h nvsdk_ngx_defs_vk.h nvsdk_ngx_defs_dlssd.h nvsdk_ngx_defs_dlssg.h
                nvsdk_ngx_loader.h nvsdk_ngx_params.h nvsdk_ngx_params_dlssd.h nvsdk_ngx_params_dlssg.h
                nvsdk_ngx_vk.h nvsdk_ngx_helpers_vk.h nvsdk_ngx_helpers_dlssd_vk.h nvsdk_ngx_helpers_dlssg_vk.h)
                list(APPEND _dlssFiles "include/${_header}")
        endforeach ()

        foreach (_file IN LISTS _dlssFiles)
                set(_dest "${DLSS_DIR}/${_file}")
                if (EXISTS "${_dest}")
                        continue()
                endif ()
                message(STATUS "Downloading DLSS ${_file}")
                # .part + rename: an interrupted download must not pass the EXISTS check
                file(DOWNLOAD "https://raw.githubusercontent.com/NVIDIA/DLSS/${DLSS_COMMIT}/${_file}" "${_dest}.part"
                        STATUS _dlssStatus)
                list(GET _dlssStatus 0 _dlssError)
                if (NOT _dlssError EQUAL 0)
                        list(GET _dlssStatus 1 _dlssMessage)
                        file(REMOVE "${_dest}.part")
                        message(FATAL_ERROR "Failed to download DLSS ${_file}: ${_dlssMessage}")
                endif ()
                file(RENAME "${_dest}.part" "${_dest}")
        endforeach ()

        # nvsdk_ngx_d.lib is MSVC /MD code: the shim supplies the static MSVC CRT pieces,
        # vcruntime140.dll the C++ EH, UCRT the rest. msvcprt/OLDNAMES have no mingw equivalent
        add_library(ngx_msvc_shim STATIC ngx_msvc_shim.cpp)
        set_target_properties(ngx_msvc_shim PROPERTIES POSITION_INDEPENDENT_CODE ON)
        add_library(ngx INTERFACE)
        target_include_directories(ngx SYSTEM INTERFACE "${DLSS_DIR}/include")
        target_link_libraries(ngx INTERFACE "${DLSS_DIR}/${_dlssLib}" ngx_msvc_shim vcruntime140)
        target_link_options(ngx INTERFACE
                "LINKER:-Xlink=-nodefaultlib:msvcprt"
                "LINKER:-Xlink=-nodefaultlib:OLDNAMES"
        )
        add_library(ThirdParty::ngx ALIAS ngx)
        # NGX loads feature dlls from the application directory
        list(TRANSFORM _dlssRuntimeDlls PREPEND "${DLSS_DIR}/")
        set(ENGINE_DLSS_RUNTIME_DLLS ${_dlssRuntimeDlls} PARENT_SCOPE)
endif ()

# --- Nsight Aftermath SDK (Debug-only GPU crash dumps & diagnostics) ---
if (WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Aftermath-sdk/include/GFSDK_Aftermath.h")
        set(_aftermathDir "${CMAKE_CURRENT_SOURCE_DIR}/Aftermath-sdk")
        add_library(aftermath INTERFACE)
        target_include_directories(aftermath SYSTEM INTERFACE "${_aftermathDir}/include")
        target_link_libraries(aftermath INTERFACE "$<$<CONFIG:Debug>:${_aftermathDir}/lib/x64/GFSDK_Aftermath_Lib.x64.lib>")
        add_library(ThirdParty::aftermath ALIAS aftermath)
        set(ENGINE_AFTERMATH_RUNTIME_DLL "${_aftermathDir}/lib/x64/GFSDK_Aftermath_Lib.x64.dll" PARENT_SCOPE)
endif ()

# --- Shader-side headers (HLSL, slangc only) ---
set(_slangIncludeDirs "${rtxdi_SOURCE_DIR}/Include" "${sharc_SOURCE_DIR}/include")
if (WIN32)
        list(APPEND _slangIncludeDirs "${nrc_SOURCE_DIR}/Include")
endif ()
set(_slangHeaders)
foreach (_dir IN LISTS _slangIncludeDirs)
        file(GLOB_RECURSE _dirHeaders "${_dir}/*.h" "${_dir}/*.hlsli")
        list(APPEND _slangHeaders ${_dirHeaders})
endforeach ()
set(ENGINE_SLANG_THIRDPARTY_INCLUDE_DIRS ${_slangIncludeDirs} PARENT_SCOPE)
# configure-time glob: a GIT_TAG bump reconfigures anyway
set(ENGINE_SLANG_THIRDPARTY_HEADERS ${_slangHeaders} PARENT_SCOPE)

# ------------------------------------------------------------------------------
set(IMGUI_SOURCES
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        # BACKENDS
        ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)

# NOTE: Keeping ImGui STATIC is highly recommended even in a shared build.
# Exporting ImGui symbols across DLL boundaries requires complex configuration.
add_library(imgui STATIC ${IMGUI_SOURCES})

# UNITY_BUILD merges all 7 imgui .cpp files into one TU — ~3-4x faster compile.
# PIC required so imgui can link into shared engine libraries.
set_target_properties(imgui PROPERTIES
        UNITY_BUILD ON
        POSITION_INDEPENDENT_CODE ON
)

target_include_directories(imgui PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui PUBLIC
        SDL3::SDL3
        Vulkan::Vulkan
)
# the engine loads the Vulkan backend's entry points (src/ui/engine_ui.cpp imGuiVulkanFunction) to name ImGui's own
# buffers, images and memory and give the memory a priority
target_compile_definitions(imgui PRIVATE IMGUI_IMPL_VULKAN_NO_PROTOTYPES)


# ------------------------------------------------------------------------------
# 8. Tracy
# ------------------------------------------------------------------------------

# Force static Tracy client library.
set(TRACY_STATIC ON CACHE BOOL "" FORCE)

# v0.14.0 defaults TRACY_ENABLE OFF; client ABI must match engine TUs
# that define TRACY_ENABLE for non-Release.
set(TRACY_ENABLE ON CACHE BOOL "Enable Tracy profiling" FORCE)

# Tracy build-time options — must be set before MakeAvailable so Tracy's
# own CMakeLists.txt picks them up when it is first configured.
# v0.14.0: TRACY_CALLSTACK is a zone call-stack depth, not a bool.
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        # Debug: higher-fidelity capture.
        set(TRACY_ON_DEMAND   ON CACHE BOOL "Tracy: connect/profile on demand" FORCE)
        set(TRACY_CALLSTACK   16 CACHE STRING "Tracy: zone call stack depth"    FORCE)
        set(TRACY_NO_EXIT     ON CACHE BOOL "Tracy: keep client alive on exit"  FORCE)
        set(TRACY_FIBERS      ON CACHE BOOL "Tracy: fiber support"              FORCE)
        set(TRACY_VERBOSE     ON CACHE BOOL "Tracy: verbose output"             FORCE)
        if (UNIX AND NOT APPLE)
                # OFF uses Tracy's abi::__cxa_demangle. ON means "we supply ___tracy_demangle".
                set(TRACY_DEMANGLE OFF CACHE BOOL "Tracy: custom demangler instead of the default" FORCE)
        else ()
                set(TRACY_DEMANGLE ON CACHE BOOL "Tracy: demangle symbol names" FORCE)
        endif ()
        set(TRACY_NO_SYSTEM_TRACING ON CACHE BOOL "Tracy: disable system tracing" FORCE)
else ()
        # Lower overhead profile for Release/RelWithDebInfo/MinSizeRel.
        set(TRACY_ON_DEMAND   ON  CACHE BOOL "Tracy: connect/profile on demand" FORCE)
        set(TRACY_CALLSTACK   ""  CACHE STRING "Tracy: zone call stack depth"   FORCE)
        set(TRACY_NO_EXIT     OFF CACHE BOOL "Tracy: keep client alive on exit" FORCE)
        set(TRACY_FIBERS      OFF CACHE BOOL "Tracy: fiber support"             FORCE)
        set(TRACY_VERBOSE     OFF CACHE BOOL "Tracy: verbose output"            FORCE)
        set(TRACY_DEMANGLE OFF CACHE BOOL "Tracy: demangle symbol names" FORCE)
        set(TRACY_NO_SYSTEM_TRACING ON CACHE BOOL "Tracy: disable system tracing" FORCE)
endif ()

engine_fetch_declare(tracy
        GIT_REPOSITORY https://github.com/wolfpld/tracy.git
        GIT_TAG v0.15.0
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE
)
message(STATUS "Downloading Tracy...")
FetchContent_MakeAvailable(tracy)

# Static client is archived into shared engine libraries.
set_target_properties(TracyClient PROPERTIES POSITION_INDEPENDENT_CODE ON)

if (WIN32)
        # Keep Windows target compatibility and required system libs for Tracy.
        target_compile_definitions(TracyClient PRIVATE WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
        target_link_libraries(TracyClient PRIVATE ws2_32 dbghelp user32)
endif ()


# ------------------------------------------------------------------------------
# Targets Definition
# ------------------------------------------------------------------------------

# 1. Headers-only interface
add_library(ThirdPartyHeaders INTERFACE)
target_include_directories(ThirdPartyHeaders INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${SLANG_EXTRACT_DIR}/include>
)
add_library(ThirdParty::headers ALIAS ThirdPartyHeaders)

# Compile it as a STATIC library
add_library(ThirdPartyImpl STATIC implementations.cpp)
# *_IMPLEMENTATION TUs must not pick up the engine PCH (guards already set).
set_source_files_properties(implementations.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)

# tiny_gltf_v3.c is compiled inside implementations.cpp (TINYGLTF3_IMPLEMENTATION includes it), not on its own

# IMPORTANT: Because this static lib will be linked into a SHARED library (engine_util.dll),
# it must be compiled with Position Independent Code (PIC).
set_target_properties(ThirdPartyImpl PROPERTIES POSITION_INDEPENDENT_CODE ON)


# 2. All-in-one Interface for libs
add_library(ThirdPartyLibs INTERFACE)

# Tracy.hpp is included from engine headers in every config (macros no-op without
# TRACY_ENABLE). The client library is only linked when profiling.
target_include_directories(ThirdPartyLibs INTERFACE
        $<BUILD_INTERFACE:${tracy_SOURCE_DIR}/public>
)
target_link_libraries(ThirdPartyLibs INTERFACE
        ThirdParty::headers
        Vulkan::Vulkan
        Vulkan::cppm
        VulkanMemoryAllocator
        ThirdParty::ktx
        glm::glm
        SDL3::SDL3
        spdlog::spdlog
        $<$<NOT:$<CONFIG:Release>>:Tracy::TracyClient>
        fmt::fmt
        imgui
        $<$<BOOL:${ENGINE_USE_MIMALLOC}>:ThirdParty::mimalloc>
        ThirdParty::meshoptimizer
        Taskflow::Taskflow
        ThirdParty::rtxdi
        ThirdParty::omm
)

# Link it to your interface so it gets the includes
target_link_libraries(ThirdPartyImpl PUBLIC ThirdPartyLibs)

if (ENGINE_USE_MIMALLOC)
        # C/C++ single-header impls compiled here: bind heap to mimalloc, not CRT.
        target_compile_definitions(ThirdPartyImpl PRIVATE
                STBI_MALLOC=mi_malloc
                STBI_REALLOC=mi_realloc
                STBI_FREE=mi_free
                STBIW_MALLOC=mi_malloc
                STBIW_REALLOC=mi_realloc
                STBIW_FREE=mi_free
                TINYGLTF3_MALLOC=mi_malloc
                TINYGLTF3_REALLOC=mi_realloc
                TINYGLTF3_FREE=mi_free
                TINYGLTF_JSON_MALLOC=mi_malloc
                TINYGLTF_JSON_REALLOC=mi_realloc
                TINYGLTF_JSON_FREE=mi_free
        )
        target_compile_options(ThirdPartyImpl PRIVATE
                -include
                mimalloc.h
                -fno-builtin-malloc
                -fno-builtin-calloc
                -fno-builtin-realloc
                -fno-builtin-free
        )
endif ()


add_library(ThirdParty::all ALIAS ThirdPartyLibs)
