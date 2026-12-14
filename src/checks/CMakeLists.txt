set(CHECKS_SOURCES
    check_harness.cpp
    check_readback.cpp
    check_suite_async_stream.cpp
    check_suite_brdf.cpp
    check_suite_denoiser.cpp
    check_suite_direct.cpp
    check_suite_indirect.cpp
    check_suite_nrc.cpp
    check_suite_pbr.cpp
    check_suite_post.cpp
    check_suite_presets.cpp
    check_suite_ptlas.cpp
    check_suite_rt_parity.cpp
    check_suite_sharc.cpp
)

add_library(engine_checks SHARED ${CHECKS_SOURCES})
target_compile_definitions(engine_checks PRIVATE ENGINE_LOG_DLL=\"checks\")
target_include_directories(engine_checks SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/ThirdParty)
target_link_libraries(engine_checks
    PUBLIC
        engine_build_config
        engine_core
        engine_scene
        engine_render
        engine_util
        ThirdParty::all
)
target_precompile_headers(engine_checks REUSE_FROM engine_pch)
