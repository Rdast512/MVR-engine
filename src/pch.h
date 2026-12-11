#pragma once
// Shared precompiled header reused across all engine DLLs and the executable (REUSE_FROM engine_pch).
// Keep only widely used, stable headers here — single-TU libraries (tiny_gltf_v3, stb_image) belong in their .cpp.

// Standard Library
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Third Party
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#define GLM_ENABLE_EXPERIMENTAL
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/hash.hpp>

#define VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE 1
#define VULKAN_HPP_NO_STD_MODULE
#include <vulkan/vk_platform.h>
#include <vulkan/vulkan_raii.hpp>
#include "vma/vk_mem_alloc.h"
#if ENGINE_USE_MIMALLOC
#include "mimalloc.h"
#endif
