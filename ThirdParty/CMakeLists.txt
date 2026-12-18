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
set(SLANG_TAG "v2026.24.1")
string(REGEX REPLACE "^v" "" SLANG_VERSION "${SLANG_TAG}")
set(SLANG_RELEASE_URL "https://github.com/shader-slang/slang/releases/download")

if (WIN32)
    set(SLANG_OS_NAME "win")
    set(SLANG_ARTIFACT_NAME "slang-${SLANG_VERSION}-windows-x86_64.zip")
    set(SLANG_ARTIFACT_SHA256 "ce59e80bc83f2d7356e77ee5bb91ba28fa22efed293c1215e1cf3ed99c2a4cd2")
elseif (UNIX AND NOT APPLE)
    set(SLANG_OS_NAME "linux")
    set(SLANG_ARTIFACT_NAME "slang-${SLANG_VERSION}-linux-x86_64.zip")
    set(SLANG_ARTIFACT_SHA256 "b5a083222eb21cbe85e33cabeed104685a3ed749ce1115a6d3fb19fd2753a34b")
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
set(FMT_MODULE OFF CACHE BOOL "" FORCE) # unused; fmt.cc misses <atomic> with libc++ release builds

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
        GIT_TAG 12.2.1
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

# fmt before spdlog: spdlog's CMake uses TARGET fmt::fmt when SPDLOG_FMT_EXTERNAL=ON.
set(_tp_fetch_names glm SDL3 fmt spdlog ImGui taskflow KTXSoftware mimalloc meshoptimizer)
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

# --- NVIDIA RTXDI 3.2 (vendored under ThirdParty/_deps/src/rtxdi) ---
add_subdirectory("${ENGINE_TP_SRC}/rtxdi" "${ENGINE_TP_BIN}/rtxdi-build")
set_target_properties(Rtxdi PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(Rtxdi SYSTEM PUBLIC "${ENGINE_TP_SRC}/rtxdi/Include")
add_library(ThirdParty::rtxdi ALIAS Rtxdi)

# --- NVIDIA DLSS / NGX SDK (vendored under ThirdParty/_deps/src/dlss) ---
set(ENGINE_DLSS_ROOT "${ENGINE_TP_SRC}/dlss/9981c6350dc58c0ce21f024fd65e31e851c31689")
add_library(ThirdPartyDlss INTERFACE)
target_include_directories(ThirdPartyDlss SYSTEM INTERFACE "${ENGINE_DLSS_ROOT}/include")
if (WIN32)
        # nvsdk_ngx_d.lib is MSVC /MD code: the shim supplies the static MSVC CRT pieces,
        # vcruntime140.dll the C++ EH, UCRT the rest; msvcprt/OLDNAMES have no mingw equivalent
        add_library(ngx_msvc_shim STATIC ngx_msvc_shim.cpp)
        set_target_properties(ngx_msvc_shim PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_link_libraries(ThirdPartyDlss INTERFACE
                "${ENGINE_DLSS_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib"
                ngx_msvc_shim
                vcruntime140
                advapi32 ole32 shell32 shlwapi version cfgmgr32 setupapi
        )
        target_link_options(ThirdPartyDlss INTERFACE
                "LINKER:-Xlink=-nodefaultlib:msvcprt"
                "LINKER:-Xlink=-nodefaultlib:OLDNAMES"
        )
        set(ENGINE_DLSS_RUNTIME_DLLS
                "${ENGINE_DLSS_ROOT}/lib/Windows_x86_64/rel/nvngx_dlssd.dll"
                CACHE INTERNAL "DLSS-RR runtime DLLs to deploy next to engine.exe"
        )
endif ()
add_library(ThirdParty::dlss ALIAS ThirdPartyDlss)

# --- NVIDIA NRD v4.17 (vendored under ThirdParty/_deps/src/nrd) ---
# Cache ShaderMake & MathLib under ENGINE_TP_SRC so all presets share one source tree.
set(SHADERMAKE_TOOL ON CACHE BOOL "" FORCE)
set(SHADERMAKE_FIND_FXC OFF CACHE BOOL "" FORCE)
set(SHADERMAKE_FIND_DXC OFF CACHE BOOL "" FORCE)
set(SHADERMAKE_FIND_SLANG OFF CACHE BOOL "" FORCE)
set(SHADERMAKE_FIND_DXC_VK ON CACHE BOOL "" FORCE)
engine_fetch_declare(shadermake
        DOWNLOAD_EXTRACT_TIMESTAMP 1
        DOWNLOAD_NO_PROGRESS 1
        URL https://github.com/NVIDIA-RTX/ShaderMake/archive/18f5a344e7ca8fa65daaf079d07bc8ce38453e05.zip
)
engine_fetch_declare(mathlib
        DOWNLOAD_EXTRACT_TIMESTAMP 1
        DOWNLOAD_NO_PROGRESS 1
        URL https://github.com/NVIDIA-RTX/MathLib/archive/refs/tags/v11.zip
)
FetchContent_MakeAvailable(shadermake mathlib)
if (TARGET ShaderMakeBlob)
        set_target_properties(ShaderMakeBlob PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif ()
# ShaderMake 18f5a344 omits <algorithm> for std::unique under Clang 23 libc++.
set(_shadermake_cpp "${ENGINE_TP_SRC}/shadermake/ShaderMake/ShaderMake.cpp")
if (EXISTS "${_shadermake_cpp}")
        file(READ "${_shadermake_cpp}" _sm_src)
        string(FIND "${_sm_src}" "#include <algorithm>" _sm_has_alg)
        if (_sm_has_alg EQUAL -1)
                string(REPLACE "#include <sstream>" "#include <algorithm>\n#include <sstream>" _sm_src "${_sm_src}")
                file(WRITE "${_shadermake_cpp}" "${_sm_src}")
        endif ()
endif ()

set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(NRD_NRI OFF CACHE BOOL "" FORCE)
set(NRD_EMBEDS_SPIRV_SHADERS ON CACHE BOOL "" FORCE)
set(NRD_EMBEDS_DXIL_SHADERS OFF CACHE BOOL "" FORCE)
set(NRD_EMBEDS_DXBC_SHADERS OFF CACHE BOOL "" FORCE)
set(NRD_SUPPORTS_HISTORY_CONFIDENCE ON CACHE BOOL "" FORCE)
# NormalEncoding::RGBA16_SNORM (4) works directly with our RGBA16F NormalRoughness guide
set(NRD_NORMAL_ENCODING "4" CACHE STRING "" FORCE)
# RoughnessEncoding::LINEAR (1) matches our linear roughness channel
set(NRD_ROUGHNESS_ENCODING "1" CACHE STRING "" FORCE)
set(NRD_SHADERS_PATH "${ENGINE_TP_BIN}/nrd-shaders" CACHE STRING "" FORCE)
if (WIN32)
        set(DXC_SPIRV_PATH "${VULKAN_SDK_ROOT}/Bin/dxc.exe" CACHE FILEPATH "" FORCE)
else ()
        set(DXC_SPIRV_PATH "${VULKAN_SDK_ROOT}/bin/dxc" CACHE FILEPATH "" FORCE)
endif ()
add_subdirectory("${ENGINE_TP_SRC}/nrd" "${ENGINE_TP_BIN}/nrd-build")
set_target_properties(NRD PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Keep third-party NRD warning-clean under Clang 23 without breaking on -Werror
target_compile_options(NRD PRIVATE -Wno-error)
target_include_directories(NRD SYSTEM PUBLIC "${ENGINE_TP_SRC}/nrd/Include")
add_library(ThirdParty::nrd ALIAS NRD)

# --- NVIDIA NRC 0.16 (vendored under ThirdParty/_deps/src/nrc; runtime-loaded DLL) ---
set(ENGINE_NRC_ROOT "${ENGINE_TP_SRC}/nrc")
add_library(ThirdPartyNrc INTERFACE)
target_include_directories(ThirdPartyNrc SYSTEM INTERFACE "${ENGINE_NRC_ROOT}/Include")
if (WIN32)
        set(ENGINE_NRC_RUNTIME_DLLS
                "${ENGINE_NRC_ROOT}/Bin/x64/NRC_Vulkan.dll"
                "${ENGINE_NRC_ROOT}/Bin/x64/cudart64_13.dll"
                "${ENGINE_NRC_ROOT}/Bin/x64/nvrtc64_130_0.dll"
                "${ENGINE_NRC_ROOT}/Bin/x64/nvrtc-builtins64_134.dll"
                CACHE INTERNAL "NRC 0.16 runtime DLLs to deploy next to engine.exe"
        )
endif ()
add_library(ThirdParty::nrc ALIAS ThirdPartyNrc)

# --- NVIDIA SHaRC 1.8.3 (vendored under ThirdParty/_deps/src/sharc; header-only shader library) ---
set(ENGINE_SHARC_ROOT "${ENGINE_TP_SRC}/sharc")
add_library(ThirdPartySharc INTERFACE)
target_include_directories(ThirdPartySharc SYSTEM INTERFACE "${ENGINE_SHARC_ROOT}/include")
add_library(ThirdParty::sharc ALIAS ThirdPartySharc)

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

# --- NVIDIA OMM SDK 1.9.2 (CPU baker static lib; excludes stb_lib.cpp to avoid ThirdPartyImpl symbol clashes) ---
set(OMM_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/_deps/src/omm")
add_library(omm_sdk STATIC
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/bake.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/bake_cpu_impl.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/bake_gpu_impl.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/debug_impl.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/serialize_impl.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/shader_bindings.cpp"
        "${OMM_SDK_ROOT}/libraries/omm-lib/src/texture_impl.cpp"
        "${OMM_SDK_ROOT}/external/xxHash/xxhash.c"
        "${OMM_SDK_ROOT}/external/lz4/lib/lz4.c"
)
target_include_directories(omm_sdk
        PUBLIC
        $<BUILD_INTERFACE:${OMM_SDK_ROOT}/libraries/omm-lib/include>
        PRIVATE
        "${OMM_SDK_ROOT}/libraries/omm-lib/src"
        "${OMM_SDK_ROOT}/libraries/omm-lib/shaders"
        "${OMM_SDK_ROOT}/external/xxHash"
        "${OMM_SDK_ROOT}/external/lz4/lib"
        "${OMM_SDK_ROOT}/external/stb"
)
target_compile_definitions(omm_sdk
        PUBLIC
        "OMM_API=extern \"C\""
        PRIVATE
        OMM_VK_S_SHIFT=100
        OMM_VK_T_SHIFT=200
        OMM_VK_B_SHIFT=300
        OMM_VK_U_SHIFT=400
        GLM_ENABLE_EXPERIMENTAL
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
)
target_link_libraries(omm_sdk PRIVATE glm::glm)
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(omm_sdk PRIVATE -msse4.1 -Wno-everything)
endif ()
set_target_properties(omm_sdk PROPERTIES POSITION_INDEPENDENT_CODE ON SKIP_PRECOMPILE_HEADERS ON)
add_library(ThirdParty::omm ALIAS omm_sdk)

# ------------------------------------------------------------------------------
# GDeflate 1.0 (NVIDIA fork of libdeflate in reference/vk_memory_decompression)
# ------------------------------------------------------------------------------
set(GDEFLATE_DIR "${CMAKE_SOURCE_DIR}/reference/vk_memory_decompression/libdeflate")
if (NOT EXISTS "${GDEFLATE_DIR}/lib/gdeflate_compress.c")
        message(FATAL_ERROR "GDeflate libdeflate not found at ${GDEFLATE_DIR}")
endif ()
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _gdeflateArchProc)
if (_gdeflateArchProc MATCHES "^(arm|aarch64)")
        set(_gdeflateArchDir "arm")
else ()
        set(_gdeflateArchDir "x86")
endif ()
set(GDEFLATE_SOURCES
        "${GDEFLATE_DIR}/lib/adler32.c"
        "${GDEFLATE_DIR}/lib/crc32.c"
        "${GDEFLATE_DIR}/lib/deflate_compress.c"
        "${GDEFLATE_DIR}/lib/deflate_decompress.c"
        "${GDEFLATE_DIR}/lib/gdeflate_compress.c"
        "${GDEFLATE_DIR}/lib/gdeflate_decompress.c"
        "${GDEFLATE_DIR}/lib/zlib_compress.c"
        "${GDEFLATE_DIR}/lib/zlib_decompress.c"
        "${GDEFLATE_DIR}/lib/utils.c"
        "${GDEFLATE_DIR}/lib/${_gdeflateArchDir}/cpu_features.c"
)
add_library(gdeflate_libdeflate STATIC ${GDEFLATE_SOURCES})
target_include_directories(gdeflate_libdeflate PUBLIC "${GDEFLATE_DIR}")
if (CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(gdeflate_libdeflate PRIVATE -Wno-everything)
        if (WIN32)
                # Pre-include stdlib.h before libdeflate's compiler_gcc.h defines _rotr64 macro (MinGW declaration clash)
                target_compile_options(gdeflate_libdeflate PRIVATE -include stdlib.h)
        endif ()
endif ()
set_target_properties(gdeflate_libdeflate PROPERTIES POSITION_INDEPENDENT_CODE ON SKIP_PRECOMPILE_HEADERS ON)
add_library(ThirdParty::gdeflate ALIAS gdeflate_libdeflate)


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
        ThirdParty::rtxdi
        Taskflow::Taskflow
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
