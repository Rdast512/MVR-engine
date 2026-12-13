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

add_library(engine_build_config INTERFACE)
target_include_directories(engine_build_config INTERFACE ${CMAKE_SOURCE_DIR}/src)
target_include_directories(engine_build_config INTERFACE ${CMAKE_SOURCE_DIR}/src/static_headers)
target_compile_definitions(engine_build_config INTERFACE
    $<$<NOT:$<CONFIG:Release>>:TRACY_ENABLE>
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

# Single shared PCH compiled once and reused by every engine DLL and the executable
add_library(engine_pch STATIC pch.cpp)
set_target_properties(engine_pch PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(engine_pch PRIVATE engine_build_config ThirdParty::all)
target_precompile_headers(engine_pch PRIVATE ${PCH_HEADER})

add_subdirectory(util)
add_subdirectory(core)
add_subdirectory(render)
add_subdirectory(scene)
if (ENGINE_BUILD_CHECKS)
    add_subdirectory(checks)
endif ()

add_library(engine_runtime SHARED core/vk_engine.cpp core/vk_engine.hpp ui/engine_ui.cpp ui/engine_ui.hpp)
target_compile_definitions(engine_runtime
    PRIVATE
        ENGINE_LOG_DLL=\"runtime\"
    PUBLIC
        ENGINE_BUILD_CHECKS=$<BOOL:${ENGINE_BUILD_CHECKS}>
)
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
if (ENGINE_BUILD_CHECKS)
    target_link_libraries(engine_runtime PRIVATE engine_checks)
endif ()

target_precompile_headers(engine_runtime REUSE_FROM engine_pch)

add_executable(engine main.cpp)
set_target_properties(engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(engine PRIVATE ENGINE_LOG_DLL=\"app\")
target_link_libraries(engine PRIVATE engine_runtime)
if (ENGINE_USE_MIMALLOC)
    target_link_libraries(engine PRIVATE ThirdParty::mimalloc)
endif ()
target_precompile_headers(engine REUSE_FROM engine_pch)
add_dependencies(engine Shaders)

if (ENGINE_USE_MIMALLOC)
    foreach (_miTarget engine_util engine_core engine_render engine_scene engine_runtime engine_checks engine)
        if (TARGET ${_miTarget})
            target_link_libraries(${_miTarget} PRIVATE engine_mi_new_delete)
        endif ()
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
    foreach(_dlssDll ${ENGINE_DLSS_RUNTIME_DLLS})
        if(EXISTS "${_dlssDll}")
            add_custom_command(TARGET engine POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_dlssDll}"
                    $<TARGET_FILE_DIR:engine>
                COMMENT "Copying DLSS runtime DLL ${_dlssDll}...")
        endif()
    endforeach()
    foreach(_nrcDll ${ENGINE_NRC_RUNTIME_DLLS})
        if(EXISTS "${_nrcDll}")
            add_custom_command(TARGET engine POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_nrcDll}"
                    $<TARGET_FILE_DIR:engine>
                COMMENT "Copying NRC runtime DLL ${_nrcDll}...")
        endif()
    endforeach()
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

    foreach (_t engine engine_runtime engine_core engine_render engine_util engine_scene engine_checks)
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES
                BUILD_WITH_INSTALL_RPATH TRUE
                INSTALL_RPATH "$ORIGIN"
                BUILD_RPATH "$ORIGIN")
        endif ()
    endforeach ()
endif()

if (ENGINE_UNITY_BUILD)
    foreach (_t engine_util engine_core engine_render engine_scene engine_runtime engine_checks)
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES UNITY_BUILD ON)
        endif ()
    endforeach ()
endif ()
