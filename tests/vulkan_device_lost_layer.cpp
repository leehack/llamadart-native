// A test-only Vulkan layer that loses the device. LLAMADART_TEST_DEVICE_LOST names the
// call that fails first with VK_ERROR_DEVICE_LOST: "submit:N" the Nth
// vkQueueSubmit since it was set, "fence:N" the Nth finished fence or semaphore
// wait, or "poll:N" for only the finished polls. Then the device stays lost and sets
// LLAMADART_TEST_DEVICE_LOST_HIT.

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace {

// The tests use one instance and one device.
PFN_vkGetInstanceProcAddr next_instance_proc;
PFN_vkGetDeviceProcAddr next_device_proc;
VkDevice the_device;
std::atomic<bool> lost{false};
std::atomic<int> calls{0};

bool loses(const char* call) {
    if (lost) return true;
    const char* mode    = std::getenv("LLAMADART_TEST_DEVICE_LOST");
    const size_t length = std::strlen(call);
    if (!mode || std::strncmp(mode, call, length) != 0 || mode[length] != ':') return false;
    if (++calls < std::atoi(mode + length + 1)) return false;
    lost = true;
    setenv("LLAMADART_TEST_DEVICE_LOST_HIT", "1", 1);
    return true;
}

template <class Function>
Function next(const char* name) {
    return reinterpret_cast<Function>(next_device_proc(the_device, name));
}

// Work already submitted finishes first, as a lost device no longer runs it:
// the application may free what it uses.
VkResult lose() {
    next<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(the_device);
    return VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL queue_submit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits,
                                            VkFence fence) {
    if (loses("submit")) return lose();
    const VkResult result = next<PFN_vkQueueSubmit>("vkQueueSubmit")(queue, count, submits, fence);
    if (result == VK_SUCCESS && count != 0 && std::getenv("LLAMADART_TEST_TRACK_SUBMIT")) {
        setenv("LLAMADART_TEST_SUBMIT_OK", "1", 1);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL get_fence_status(VkDevice device, VkFence fence) {
    const VkResult result = next<PFN_vkGetFenceStatus>("vkGetFenceStatus")(device, fence);
    // ggml polls, so only a poll that finds the fence signalled counts.
    if (result == VK_SUCCESS && (loses("poll") || loses("fence"))) {
        return lose();
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL wait_for_fences(VkDevice device, uint32_t count, const VkFence* fences,
                                               VkBool32 all, uint64_t timeout) {
    if (loses("fence")) return lose();
    return next<PFN_vkWaitForFences>("vkWaitForFences")(device, count, fences, all, timeout);
}

VKAPI_ATTR VkResult VKAPI_CALL wait_semaphores(VkDevice device, const VkSemaphoreWaitInfo* info,
                                               uint64_t timeout) {
    if (loses("fence")) return lose();
    return next<PFN_vkWaitSemaphores>("vkWaitSemaphores")(device, info, timeout);
}

template <class Info>
Info* chain_link(const void* chain, VkStructureType type) {
    auto* info = static_cast<Info*>(const_cast<void*>(chain));
    while (info && !(info->sType == type && info->function == VK_LAYER_LINK_INFO)) {
        info = static_cast<Info*>(const_cast<void*>(info->pNext));
    }
    return info;
}

VKAPI_ATTR VkResult VKAPI_CALL create_instance(const VkInstanceCreateInfo* create,
                                               const VkAllocationCallbacks* allocator, VkInstance* instance) {
    auto* link = chain_link<VkLayerInstanceCreateInfo>(create->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    next_instance_proc = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    return reinterpret_cast<PFN_vkCreateInstance>(next_instance_proc(nullptr, "vkCreateInstance"))(
        create, allocator, instance);
}

VKAPI_ATTR VkResult VKAPI_CALL create_device(VkPhysicalDevice physical, const VkDeviceCreateInfo* create,
                                             const VkAllocationCallbacks* allocator, VkDevice* device) {
    auto* link = chain_link<VkLayerDeviceCreateInfo>(create->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    const auto instance_proc = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    next_device_proc         = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo       = link->u.pLayerInfo->pNext;
    const VkResult result    = reinterpret_cast<PFN_vkCreateDevice>(instance_proc(nullptr, "vkCreateDevice"))(
        physical, create, allocator, device);
    if (result == VK_SUCCESS) the_device = *device;
    return result;
}

PFN_vkVoidFunction intercepted(const char* name) {
#define INTERCEPT(vulkan, mine) \
    if (std::strcmp(name, vulkan) == 0) return reinterpret_cast<PFN_vkVoidFunction>(mine)
    INTERCEPT("vkCreateDevice", create_device);
    INTERCEPT("vkQueueSubmit", queue_submit);
    INTERCEPT("vkGetFenceStatus", get_fence_status);
    INTERCEPT("vkWaitForFences", wait_for_fences);
    INTERCEPT("vkWaitSemaphores", wait_semaphores);
    INTERCEPT("vkWaitSemaphoresKHR", wait_semaphores);
    return nullptr;
}

}  // namespace

extern "C" {

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* name) {
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    }
    const auto mine = intercepted(name);
    return mine ? mine : next_device_proc(device, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                              const char* name) {
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr);
    }
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    }
    if (std::strcmp(name, "vkCreateInstance") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(create_instance);
    }
    const auto mine = intercepted(name);
    if (mine || instance == nullptr) return mine;
    return next_instance_proc(instance, name);
}
}
