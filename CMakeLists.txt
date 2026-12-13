cmake_minimum_required(VERSION 3.29)

# Compiler launcher must be set before project() so try_compile is cached too.
find_program(CCACHE_PROGRAM ccache HINTS "C:/msys64/clang64/bin" "C:/msys64/usr/bin")
if (CCACHE_PROGRAM)
  # depend_mode uses the compiler's -MD/-MF depfile instead of running a second preprocessor pass;
  # pch_defines/time_macros/include_file_* sloppiness keeps PCH users cacheable
  set(_ccacheLauncher
      "${CCACHE_PROGRAM}"
      "depend_mode=true"
      "sloppiness=pch_defines,time_macros,include_file_mtime,include_file_ctime")
  set(CMAKE_C_COMPILER_LAUNCHER ${_ccacheLauncher})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${_ccacheLauncher})
endif ()

project(engine)

if (CCACHE_PROGRAM)
  message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
else ()
  message(WARNING "ccache not found. Install it to speed up recompilation (e.g., 'pacman -S mingw-w64-clang-x86_64-ccache' in MSYS2).")
endif ()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(BUILD_SHARED_LIBS ON) # default; individual FetchContent libs override
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_PCH_INSTANTIATE_TEMPLATES ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

option(ENABLE_SANITIZERS "ASan+UBSan in Debug (engine and third-party)" OFF)
option(ENGINE_ENABLE_COVERAGE "Clang source-based coverage in Debug (engine targets)" OFF)
option(ENGINE_UNITY_BUILD "UNITY_BUILD on engine libraries" OFF)
option(ENGINE_BUILD_CHECKS "Build isolated engine_checks verification DLL" OFF)
option(ENGINE_USE_MIMALLOC "Use mimalloc for engine and third-party allocations" ON)

if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  message(FATAL_ERROR "Unsupported compiler: ${CMAKE_CXX_COMPILER_ID}. This project targets Clang toolchains.")
endif ()

# Own per-config flags. Do not put -O/-g in the toolchain file — there is no
# Debug vs Release there, and FetchContent would still need the same flags.
# Directory-scope add_compile_options / add_link_options inherit into
# ThirdParty so SDL, fmt, KTX, etc. get the same -O/-g as engine targets.
foreach (_lang C CXX)
  set(CMAKE_${_lang}_FLAGS_DEBUG "")
  set(CMAKE_${_lang}_FLAGS_RELEASE "")
  set(CMAKE_${_lang}_FLAGS_RELWITHDEBINFO "")
endforeach ()

function(engine_add_config_compile_options config)
  foreach (flag IN LISTS ARGN)
    add_compile_options("$<$<CONFIG:${config}>:${flag}>")
  endforeach ()
endfunction()

function(engine_add_config_link_options config)
  foreach (flag IN LISTS ARGN)
    add_link_options("$<$<CONFIG:${config}>:${flag}>")
  endforeach ()
endfunction()

if (WIN32)
  # CodeView + global type hashes (PDB only, no duplicate DWARF) cuts .obj/.dll size ~40% and speeds up lld PDB merges
  engine_add_config_compile_options(Debug
      -O0 -g -gcodeview -Xclang -gcodeview-ghash -march=native -mtune=native -pthread)
  engine_add_config_compile_options(Release
      -O3 -march=native -mtune=native -pthread -flto=thin)
  engine_add_config_compile_options(RelWithDebInfo
      -O2 -gline-tables-only -gcodeview -Xclang -gcodeview-ghash -march=native -mtune=native -pthread)
  engine_add_config_link_options(Debug -pthread)
  # the cache lets a relink re-optimize only the modules that changed
  engine_add_config_link_options(Release -pthread -flto=thin "-Wl,--thinlto-cache-dir=${CMAKE_BINARY_DIR}/thinlto-cache")
  engine_add_config_link_options(RelWithDebInfo -pthread)
  add_link_options("$<$<CONFIG:Debug,RelWithDebInfo>:-Wl,--pdb=>")
else ()
  engine_add_config_compile_options(Debug
      -ggdb -Og -march=native -mtune=native -pthread)
  engine_add_config_compile_options(Release
      -O3 -march=native -mtune=native -pthread -flto=thin)
  engine_add_config_compile_options(RelWithDebInfo
      -O2 -ggdb -march=native -mtune=native -pthread)
  engine_add_config_link_options(Debug -pthread)
  engine_add_config_link_options(Release -pthread -flto=thin)
  engine_add_config_link_options(RelWithDebInfo -pthread)
endif ()

add_compile_definitions($<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
# Debug logs to both console and logs/engine.log; Release/RelWithDebInfo log to logs/engine.log only
add_compile_definitions(
    $<$<CONFIG:Debug>:ENGINE_LOG_TEE_FILE=1>
    $<$<NOT:$<CONFIG:Debug>>:ENGINE_LOG_TO_FILE=1>
)

# ccache can only cache PCH users when the PCH carries no timestamp
if (CCACHE_PROGRAM)
  add_compile_options("$<$<COMPILE_LANG_AND_ID:CXX,Clang>:SHELL:-Xclang -fno-pch-timestamp>")
endif ()

# ASan/UBSan are Debug-only. Release/RelWithDebInfo never get -fsanitize even if
# ENABLE_SANITIZERS is ON (CLion cache). Release presets force the option OFF.
if (ENABLE_SANITIZERS)
  add_compile_options("$<$<CONFIG:Debug>:-fsanitize=address,undefined>"
      "$<$<CONFIG:Debug>:-fno-omit-frame-pointer>"
      "$<$<CONFIG:Debug>:-fno-optimize-sibling-calls>")
  add_link_options("$<$<CONFIG:Debug>:-fsanitize=address,undefined>")
  message(STATUS "Sanitizers: ASan+UBSan on Debug only")
else ()
  message(STATUS "Sanitizers: OFF")
endif ()

message(STATUS "CMAKE_Version: ${CMAKE_VERSION}")
message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
message(STATUS "ENABLE_SANITIZERS: ${ENABLE_SANITIZERS}")
message(STATUS "ENGINE_ENABLE_COVERAGE: ${ENGINE_ENABLE_COVERAGE}")
message(STATUS "ENGINE_BUILD_CHECKS: ${ENGINE_BUILD_CHECKS}")
message(STATUS "=== TOOLCHAIN VERIFICATION ===")
message(STATUS "C   compiler:   ${CMAKE_C_COMPILER}")
message(STATUS "CXX compiler:   ${CMAKE_CXX_COMPILER}")
message(STATUS "RC  compiler:   ${CMAKE_RC_COMPILER}")
message(STATUS "Linker:         ${CMAKE_LINKER}")
message(STATUS "Linker type:    ${CMAKE_LINKER_TYPE}")
message(STATUS "AR:             ${CMAKE_AR}")
message(STATUS "RANLIB:         ${CMAKE_RANLIB}")
message(STATUS "NM:             ${CMAKE_NM}")
message(STATUS "STRIP:          ${CMAKE_STRIP}")
message(STATUS "OBJCOPY:        ${CMAKE_OBJCOPY}")
message(STATUS "OBJDUMP:        ${CMAKE_OBJDUMP}")
message(STATUS "Make program:   ${CMAKE_MAKE_PROGRAM}")
message(STATUS "CXX flags:      ${CMAKE_CXX_FLAGS}")
message(STATUS "C flags:        ${CMAKE_C_FLAGS}")
message(STATUS "==============================")

# --- Add Dependencies (Vendored) ---
add_subdirectory(ThirdParty)

set(CMAKE_VERBOSE_MAKEFILE OFF)

# Place all runtime and library outputs in the build root so DLLs sit next to the executable
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
foreach (CONFIG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  string(TOUPPER ${CONFIG} CONFIG_UPPER)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_UPPER} ${CMAKE_BINARY_DIR})
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_UPPER} ${CMAKE_BINARY_DIR})
endforeach ()

# --- Shader Compilation (Slang only) ---
# Library modules (types, core/, geometry/, material/, …) are imported, not compiled on their own.
# Compile units live in shaders/passes/ and each lists its slangc -entry names.
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/shaders)
set(ENGINE_SLANG_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(ENGINE_SLANG_INCLUDE_ARGS -I ${ENGINE_SLANG_INCLUDE_DIR})

if (WIN32)
  set(SLANGC_EXECUTABLE "${CMAKE_SOURCE_DIR}/ThirdParty/Slang-win/bin/slangc.exe")
else ()
  set(SLANGC_EXECUTABLE "${CMAKE_SOURCE_DIR}/ThirdParty/Slang-linux/bin/slangc")
endif ()

# -----------------------------------------------------------------------------
# Slang capabilities ↔ Device::requiredDeviceExtension (vk_device.hpp)
# + Vulkan 1.2–1.4 core shader features used by this engine.
#
# Only SPIR-V / shading features that slangc exposes are listed. Non-shader
# device extensions (swapchain, present, memory budget/priority, multi-draw,
# DGC, shader object, maintenance*, …) have no Slang capability and are omitted.
# -----------------------------------------------------------------------------
# Prefer SPV_* extension caps + spv* feature bits. Avoid stage meta-caps
# (meshshading / raytracing / rayquery) — they can restrict VS/FS entry points.
set(ENGINE_SLANG_CAPABILITIES
    # Baseline target
    SPIRV_1_6
    vk_mem_model

    # Vulkan 1.2 core: buffer device address / SSBO-as-pointer (BDA push / ObjectUB) + 64-bit atomics (SHaRC, M8.4)
    SPV_EXT_physical_storage_buffer
    GL_EXT_buffer_reference
    spvInt64Atomics

    # Vulkan 1.2 core: descriptor indexing (non-uniform resource indexing)
    SPV_EXT_descriptor_indexing
    spvShaderNonUniform

    # Vulkan 1.3 core: demote to helper invocation
    SPV_EXT_demote_to_helper_invocation

    # vk::KHRShaderUntypedPointersExtensionName
    SPV_KHR_untyped_pointers

    # vk::EXTDescriptorHeapExtensionName
    SPV_EXT_descriptor_heap
    spvDescriptorHeapEXT

    # vk::EXTMeshShaderExtensionName
    SPV_EXT_mesh_shader
    spvMeshShadingEXT

    # vk::KHRFragmentShaderBarycentricExtensionName: SV_Barycentrics in mesh_debug
    SPV_KHR_fragment_shader_barycentric
    spvFragmentBarycentricKHR

    # vk::KHRAccelerationStructureExtensionName + vk::KHRRayTracingPipelineExtensionName
    SPV_KHR_ray_tracing
    spvRayTracingKHR

    # vk::KHRRayQueryExtensionName
    SPV_KHR_ray_query
    spvRayQueryKHR

    # vk::EXTRayTracingInvocationReorderExtensionName
    SPV_EXT_shader_invocation_reorder
    spvShaderInvocationReorderEXT

    # vk::NVClusterAccelerationStructureExtensionName
    SPV_NV_cluster_acceleration_structure
    spvRayTracingClusterAccelerationStructureNV

    # vk::KHRRayTracingPositionFetchExtensionName
    SPV_KHR_ray_tracing_position_fetch
    spvRayQueryPositionFetchKHR
    spvRayTracingPositionFetchKHR
)
# Join with '+' for a single slangc -capability argument.
list(JOIN ENGINE_SLANG_CAPABILITIES "+" ENGINE_SLANG_CAPABILITY_STRING)
message(STATUS "Slang shader capabilities: ${ENGINE_SLANG_CAPABILITY_STRING}")

# Debug / empty: -g3 -O0. RelWithDebInfo: -g2 -O2. Release/MinSizeRel: -g0 -O3.
# Always emit non-empty args via $<IF:...> — bare $<$<CONFIG:...>:-flag> leaves
# "" placeholders that slangc treats as inputs.
set(ENGINE_SLANG_CONFIG_FLAGS
    "$<IF:$<OR:$<CONFIG:Debug>,$<CONFIG:>>,-g3,$<IF:$<CONFIG:RelWithDebInfo>,-g2,-g0>>"
    "$<IF:$<OR:$<CONFIG:Debug>,$<CONFIG:>>,-O0,$<IF:$<CONFIG:RelWithDebInfo>,-O2,-O3>>"
)

# shared by engine passes and test shaders
set(ENGINE_SLANG_FLAGS
    -target spirv
    -profile sm_6_10
    -capability ${ENGINE_SLANG_CAPABILITY_STRING}
    -matrix-layout-column-major
    -fvk-use-entrypoint-name
    -fvk-use-scalar-layout
    ${ENGINE_SLANG_INCLUDE_ARGS}
    ${ENGINE_SLANG_CONFIG_FLAGS}
)

set(COMPILED_SHADERS)

function(engine_add_slang_pass rel_path)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "ENTRIES;FLAGS")
  set(_src "${ENGINE_SLANG_INCLUDE_DIR}/${rel_path}")
  get_filename_component(_rel_dir ${rel_path} DIRECTORY)
  get_filename_component(_name_we ${_src} NAME_WE)
  if (_rel_dir STREQUAL "")
    set(_out_dir "${CMAKE_BINARY_DIR}/shaders")
  else ()
    set(_out_dir "${CMAKE_BINARY_DIR}/shaders/${_rel_dir}")
  endif ()
  set(_spv "${_out_dir}/${_name_we}.spv")

  set(_entry_args)
  foreach (_e IN LISTS ARG_ENTRIES)
    list(APPEND _entry_args -entry ${_e})
  endforeach ()

  add_custom_command(
      OUTPUT ${_spv}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${_out_dir}
      COMMAND ${SLANGC_EXECUTABLE}
      ${_src}
      ${ENGINE_SLANG_FLAGS}
      ${ARG_FLAGS}
      ${_entry_args}
      -depfile ${_spv}.d
      -o ${_spv}
      DEPENDS ${_src}
      DEPFILE ${_spv}.d
      COMMENT "Compiling Slang shader ${rel_path}"
      VERBATIM
  )
  set(COMPILED_SHADERS ${_spv} ${COMPILED_SHADERS} PARENT_SCOPE)
endfunction()

engine_add_slang_pass(passes/scene_update.slang ENTRIES sceneUpdateMain)
engine_add_slang_pass(passes/ptlas_build_ops.slang ENTRIES ptlasBuildOpsMain)
engine_add_slang_pass(passes/cull_instances.slang ENTRIES cullInstancesPhase1Main preparePhase1GroupDispatchMain cullInstancesPhase2Main preparePhase2GroupDispatchMain)
engine_add_slang_pass(passes/cull_groups.slang ENTRIES cullGroupsPhase1Main)
engine_add_slang_pass(passes/cull_clusters.slang ENTRIES cullClustersPhase2Main)
engine_add_slang_pass(passes/cull_build_draws.slang ENTRIES buildPhase1DrawsMain buildPhase2DrawsMain)
engine_add_slang_pass(passes/vis_raster.slang ENTRIES visMeshIndirectMain visMeshDgcMain visFragMain)
engine_add_slang_pass(passes/vis_raster_alpha.slang ENTRIES visAlphaMeshIndirectMain visAlphaMeshDgcMain visAlphaFragMain)
engine_add_slang_pass(passes/vis_resolve.slang ENTRIES visResolveMain)
engine_add_slang_pass(passes/vis_classify.slang ENTRIES visClassifyMain visBuildResolveArgsMain)
engine_add_slang_pass(passes/vis_resolve_bin.slang ENTRIES visResolveBin0Main visResolveBin1Main visResolveBin2Main visResolveBin3Main)
engine_add_slang_pass(passes/hiz_build.slang ENTRIES hizFirstMain hizFirstMsaaMain hizNextMain)
engine_add_slang_pass(passes/hiz_debug.slang ENTRIES hizDebugVertMain hizDebugFragMain)
engine_add_slang_pass(passes/rt_debug.slang ENTRIES rtDebugMain)
engine_add_slang_pass(passes/light_world.slang ENTRIES lightWorldMain)
engine_add_slang_pass(
    passes/light_pdf_mips.slang
    ENTRIES lightPdfInitMain lightPdfDownsampleMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/rtxdi_presample.slang
    ENTRIES rtxdiPresampleLocalMain rtxdiPresampleRegirMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/rtxdi_direct.slang
    ENTRIES rtxdiStreamingRisMain rtxdiInitialSampleMain rtxdiTemporalMain rtxdiSpatialMain rtxdiShadeMain rtxdiReferenceMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/rtxdi_gi_temporal.slang
    ENTRIES rtxdiGiTemporalMain rtxdiGiSpatialMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/rtxdi_gi_shade.slang
    ENTRIES rtxdiGiShadeMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/combine.slang
    ENTRIES combineMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/pathtrace.slang
    ENTRIES pathtraceMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/nrc/Include" -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/sharc/include" -warnings-disable 30081,41018
)
engine_add_slang_pass(
    passes/nrc_update.slang
    ENTRIES nrcUpdateMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/nrc/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/nrc_resolve.slang
    ENTRIES nrcResolveMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/nrc/Include" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/sharc_update.slang
    ENTRIES sharcUpdateMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/rtxdi/Include" -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/sharc/include" -warnings-disable 30081,41018
)
engine_add_slang_pass(
    passes/sharc_resolve.slang
    ENTRIES sharcResolveMain sharcClearMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/sharc/include" -warnings-disable 30081,41018
)
engine_add_slang_pass(passes/accumulate.slang ENTRIES accumulateMain)
engine_add_slang_pass(
    passes/nrd_pack.slang
    ENTRIES nrdPackMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/nrd/Shaders" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/nrd_remodulate.slang
    ENTRIES nrdRemodulateMain
    FLAGS -I "${CMAKE_SOURCE_DIR}/ThirdParty/_deps/src/nrd/Shaders" -warnings-disable 30081
)
engine_add_slang_pass(
    passes/rtxdi_confidence.slang
    ENTRIES rtxdiGradientsMain rtxdiGradientsFilterMain rtxdiConfidenceMain
)
engine_add_slang_pass(passes/auto_exposure.slang ENTRIES exposureHistogramMain exposureAdaptMain)
engine_add_slang_pass(passes/composite.slang ENTRIES compositeVertMain compositeFragMain)
if (ENGINE_BUILD_CHECKS)
  engine_add_slang_pass(passes/brdf_check.slang ENTRIES brdfCheckMain)
endif ()

add_custom_target(Shaders ALL DEPENDS ${COMPILED_SHADERS})

# --- Paths Definitions ---
file(TO_CMAKE_PATH "${CMAKE_BINARY_DIR}/shaders" ENGINE_SHADER_DIR_PATH)
file(TO_CMAKE_PATH "${CMAKE_SOURCE_DIR}/models" ENGINE_MODELS_DIR_PATH)
file(TO_CMAKE_PATH "${CMAKE_SOURCE_DIR}/textures" ENGINE_TEXTURES_DIR_PATH)

add_subdirectory(src)
add_subdirectory(tools)

if (EXISTS "${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt")
  enable_testing()
  add_subdirectory(tests)
endif ()
