# Root CMake for engine source modules

set(PCH_HEADER ${CMAKE_SOURCE_DIR}/src/pch.h)

# [COVERAGE] Directory-scoped flags — apply to every engine_* shared lib AND
# the engine executable defined below. Off unless ENGINE_ENABLE_COVERAGE=ON.
#
# WHY all targets (not just the exe):
#   -fprofile-instr-generate at *compile* time instruments the code and emits
#   counter arrays. But without the SAME flag at *link* time, the linker never
#   emits the CRT initializer (__llvm_profile_init / .CRT$XCOV entry) that
#   registers those arrays with the profile runtime at DLL load time.
#   Result without it: engine_core.dll counters exist but are never seen by
#   the runtime → absent from the .profraw → absent from the coverage report.
#
# WHY not linking the runtime into each DLL:
#   -fprofile-instr-generate on an *executable* link automatically pulls in
#   libclang_rt.profile (static or shared depending on the toolchain). On a
#   *shared library* link, Clang emits only the registration hooks and skips
#   the runtime library itself — so each DLL registers with whichever runtime
#   is loaded (the exe’s), instead of bringing its own conflicting copy.
#
# LLVM_PROFILE_FILE=%m.profraw (set in the CLion run config) is recommended.
# %m expands to a per-module magic number, creating one .profraw per DLL + exe
# so each module flushes independently. CLion then merges them before calling
# llvm-cov export.
if (ENGINE_ENABLE_COVERAGE AND WIN32)
    add_compile_options("$<$<CONFIG:Debug>:-fprofile-instr-generate>")
    add_link_options("$<$<CONFIG:Debug>:-fprofile-instr-generate>")
endif ()

set(_engineAftermathEnabled OFF)
if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug" AND TARGET ThirdParty::aftermath)
    set(_engineAftermathEnabled ON)
endif ()

add_library(engine_build_config INTERFACE)
target_include_directories(engine_build_config INTERFACE ${CMAKE_SOURCE_DIR}/src)
target_include_directories(engine_build_config INTERFACE ${CMAKE_SOURCE_DIR}/src/static_headers)
target_compile_definitions(engine_build_config INTERFACE
    $<$<NOT:$<CONFIG:Release>>:TRACY_ENABLE>
    ENGINE_ENABLE_AFTERMATH=$<BOOL:${_engineAftermathEnabled}>
    ENGINE_USE_MIMALLOC=$<BOOL:${ENGINE_USE_MIMALLOC}>
    ENGINE_SHADER_DIR="${ENGINE_SHADER_DIR_PATH}"
    ENGINE_MODELS_DIR="${ENGINE_MODELS_DIR_PATH}"
    ENGINE_TEXTURES_DIR="${ENGINE_TEXTURES_DIR_PATH}"
)
target_compile_options(engine_build_config INTERFACE
    $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wall>
    $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wextra>
    $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wpedantic>
)
if (ENGINE_USE_MIMALLOC)
    target_compile_options(engine_build_config INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-fno-builtin-malloc>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fno-builtin-calloc>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fno-builtin-realloc>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fno-builtin-free>
    )
endif ()
if (ENGINE_USE_MIMALLOC)
    set(ENGINE_MI_WRAP_LINK_OPTIONS
        "LINKER:--wrap=malloc"
        "LINKER:--wrap=calloc"
        "LINKER:--wrap=realloc"
        "LINKER:--wrap=free"
        "LINKER:--wrap=aligned_alloc"
    )
    target_link_options(engine_build_config INTERFACE ${ENGINE_MI_WRAP_LINK_OPTIONS})
endif ()

add_subdirectory(util)
add_subdirectory(core)
add_subdirectory(render)
add_subdirectory(scene)

# ui/engine_ui.cpp is empty when Constants.h sets ENGINE_ENABLE_IMGUI to 0
add_library(engine_runtime SHARED core/vk_engine.cpp core/vk_engine.hpp
    ui/engine_ui.cpp ui/engine_ui.hpp ui/settings_rows.hpp ui/settings_window.cpp ui/settings_window.hpp ui/ui_color.hpp)
target_compile_definitions(engine_runtime PRIVATE ENGINE_LOG_DLL=\"runtime\")
# public: main.cpp includes vk_engine.hpp, whose members depend on it
target_compile_definitions(engine_runtime PUBLIC ENGINE_ENABLE_CHECKS=$<BOOL:${ENGINE_BUILD_CHECKS}>)
target_link_libraries(engine_runtime
    PUBLIC
        engine_build_config
        engine_core
        engine_render
        engine_util
        engine_scene
        ThirdParty::all
)

target_link_libraries(engine_runtime PRIVATE
        ${CMAKE_DL_LIBS}
)

target_precompile_headers(engine_runtime PRIVATE ${PCH_HEADER})

# engine checks, bench and settings lab (spec/features/planned/checks_dll.md); engine_runtime owns one CheckHarness
if (ENGINE_BUILD_CHECKS)
    add_library(engine_checks SHARED
        checks/check_harness.cpp checks/check_harness.hpp
        checks/check_passes.cpp checks/check_passes.hpp checks/check_types.hpp
        checks/check_images.cpp checks/check_images.hpp checks/check_poses.hpp
        checks/convergence_metrics.cpp checks/convergence_metrics.hpp checks/gi_settings_sets.hpp
        checks/engine_bench.cpp checks/engine_bench.hpp
        checks/engine_motion_test.cpp checks/engine_motion_test.hpp
        checks/engine_guide_capture.cpp checks/engine_guide_capture.hpp
        checks/engine_cull_check.cpp checks/engine_cull_check.hpp
        checks/engine_ray_check.cpp checks/engine_ray_check.hpp
        checks/engine_gi_check.cpp checks/engine_gi_check.hpp
        checks/engine_dlss_check.cpp checks/engine_dlss_check.hpp
        checks/engine_temporal_check.cpp checks/engine_temporal_check.hpp
        checks/lab/engine_lab.cpp checks/lab/engine_lab.hpp checks/lab/lab_cases.hpp
        checks/lab/lab_metrics.cpp checks/lab/lab_metrics.hpp checks/lab/lab_plan.cpp checks/lab/lab_plan.hpp)
    target_compile_definitions(engine_checks PRIVATE ENGINE_LOG_DLL=\"checks\")
    target_link_libraries(engine_checks
        PUBLIC
            engine_build_config
            engine_core
            engine_render
            engine_scene
            engine_util
            ThirdParty::all
    )
    target_precompile_headers(engine_checks PRIVATE ${PCH_HEADER})
    target_link_libraries(engine_runtime PRIVATE engine_checks)
    set(ENGINE_CHECKS_TARGET engine_checks)
endif ()

add_executable(engine main.cpp)
target_compile_definitions(engine PRIVATE ENGINE_LOG_DLL=\"app\")
target_link_libraries(engine PRIVATE engine_runtime)
if (ENGINE_USE_MIMALLOC)
    target_link_libraries(engine PRIVATE ThirdParty::mimalloc)
endif ()
target_precompile_headers(engine PRIVATE ${PCH_HEADER})
add_dependencies(engine Shaders)

if (ENGINE_USE_MIMALLOC)
    foreach (_miTarget engine_util engine_core engine_render engine_scene ${ENGINE_CHECKS_TARGET} engine_runtime engine)
        target_link_libraries(${_miTarget} PRIVATE engine_mi_new_delete)
    endforeach ()

    # fmt::detail::allocate mallocs inside libfmt while basic_memory_buffer frees inline in the caller
    foreach (_miTarget fmt spdlog)
        target_link_options(${_miTarget} PRIVATE ${ENGINE_MI_WRAP_LINK_OPTIONS})
        target_link_libraries(${_miTarget} PRIVATE engine_mi_new_delete ThirdParty::mimalloc)
    endforeach ()
endif ()

if(WIN32)
    # Copy third-party DLLs needed at runtime next to the executable
    set(SHARED_LIBS_TO_COPY
        SDL3::SDL3
        ktx
        fmt::fmt
        spdlog::spdlog
    )

    if (ENGINE_USE_MIMALLOC)
        list(APPEND SHARED_LIBS_TO_COPY ThirdParty::mimalloc)
    endif ()

    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        list(APPEND SHARED_LIBS_TO_COPY Tracy::TracyClient)
    endif()

    foreach(_LIB ${SHARED_LIBS_TO_COPY})
        if(TARGET ${_LIB})
            get_target_property(_type ${_LIB} TYPE)
            if("${_type}" STREQUAL "SHARED_LIBRARY" OR "${_type}" STREQUAL "MODULE_LIBRARY")
                add_custom_command(TARGET engine POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:${_LIB}>
                        $<TARGET_FILE_DIR:engine>
                    COMMENT "Copying DLL for ${_LIB}...")
            endif()
        endif()
    endforeach()
    # engine_* DLLs already land in CMAKE_RUNTIME_OUTPUT_DIRECTORY (== binary dir)
else()
    # On Linux copy third-party shared libs next to the executable
    set(SHARED_LIBS_TO_COPY
        SDL3::SDL3
        ktx
        fmt::fmt
        spdlog::spdlog
        glm::glm
    )

    if (ENGINE_USE_MIMALLOC)
        list(APPEND SHARED_LIBS_TO_COPY ThirdParty::mimalloc)
    endif ()

    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        list(APPEND SHARED_LIBS_TO_COPY Tracy::TracyClient)
    endif()

    foreach(_LIB ${SHARED_LIBS_TO_COPY})
        if(TARGET ${_LIB})
            get_target_property(_type ${_LIB} TYPE)
            if("${_type}" STREQUAL "SHARED_LIBRARY" OR "${_type}" STREQUAL "MODULE_LIBRARY")
                add_custom_command(TARGET engine POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:${_LIB}>
                        $<TARGET_FILE_DIR:engine>
                    COMMAND ${CMAKE_COMMAND} -E create_symlink
                        $<TARGET_FILE:${_LIB}>
                        $<TARGET_FILE_DIR:engine>/$<TARGET_SONAME_FILE_NAME:${_LIB}>
                    COMMAND ${CMAKE_COMMAND} -E create_symlink
                        $<TARGET_FILE:${_LIB}>
                        $<TARGET_FILE_DIR:engine>/$<TARGET_LINKER_FILE_NAME:${_LIB}>
                    COMMENT "Copying shared lib (and SONAME links) for ${_LIB}...")
            endif()
        endif()
    endforeach()

    foreach (_t engine engine_runtime engine_core engine_render engine_util engine_scene ${ENGINE_CHECKS_TARGET})
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES
                BUILD_WITH_INSTALL_RPATH TRUE
                INSTALL_RPATH "$ORIGIN"
                BUILD_RPATH "$ORIGIN")
        endif ()
    endforeach ()
endif()

if (ENGINE_UNITY_BUILD)
    foreach (_t engine_util engine_core engine_render engine_scene ${ENGINE_CHECKS_TARGET} engine_runtime)
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES UNITY_BUILD ON)
        endif ()
    endforeach ()
endif ()
