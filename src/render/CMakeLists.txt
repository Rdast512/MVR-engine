set(RENDER_SOURCES
    vk_culling.cpp
    vk_dgc.cpp
    vk_gbuffer.cpp
    vk_hiz.cpp
    vk_material_bins.cpp
    vk_renderer.cpp
    vk_shader_objects.cpp
    ../gi/vk_nrc.cpp
    ../gi/vk_sharc.cpp
    ../lighting/vk_combine.cpp
    ../lighting/vk_indirect_pt.cpp
    ../lighting/vk_light_presample.cpp
    ../lighting/vk_restir_gi.cpp
    ../lighting/vk_rtxdi.cpp
    ../post/vk_dlss_rr.cpp
    ../post/vk_nrd.cpp
    ../post/vk_post.cpp
    ../rt/vk_ptlas.cpp
)

add_library(engine_render SHARED ${RENDER_SOURCES})
target_compile_definitions(engine_render PRIVATE ENGINE_LOG_DLL=\"render\")
target_link_libraries(engine_render PUBLIC engine_build_config engine_core engine_util engine_scene ThirdParty::all)
target_link_libraries(engine_render PRIVATE ThirdParty::dlss ThirdParty::nrd ThirdParty::nrc ThirdParty::sharc)
target_precompile_headers(engine_render REUSE_FROM engine_pch)
