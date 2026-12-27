#include "renderer.h"
#include "fatal.h"
#include "surface.h"
#include "gpu_api.h"

#define VK_USE_PLATFORM_WIN32_KHR
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_vulkan.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_MSC_SECURE_CRT
#define STBIW_WINDOWS_UTF8
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

extern "C" VkResult glfwCreateWindowSurface(VkInstance, GLFWwindow*, const VkAllocationCallbacks*, VkSurfaceKHR*);

#define VK(call) vkCheck((call), #call, __LINE__)
static void vkCheck(VkResult r, const char* what, int line) {
    if (r >= 0) return;
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY)
        fatal("Not enough graphics or system memory. Close other apps and reduce the grain count.");
    fatal("Windows could not draw the simulation. Update your " GPU_VENDOR " driver and restart.\nVulkan error %d at renderer.cpp:%d\n%s", (int)r, line, what);
}
static void fail(const char* msg) { fatal("%s", msg); }

namespace {
constexpr VkFormat kColor = VK_FORMAT_R16G16B16A16_SFLOAT, kNormal = VK_FORMAT_R8G8B8A8_SNORM,
                   kDepth = VK_FORMAT_D32_SFLOAT, kAo = VK_FORMAT_R8_UNORM;

struct FrameUbo {                          // matches shaders/frame.glsl
    float viewProj[16];
    struct { float view[16], fit[4], texel[4]; } light;
    float camPos[4], camRight[4], camUp[4], camFwd[4], toLight[4], boxMin[4], boxMax[4], viewSize[4], ball[4];
};
struct Image { VkImage image{}; VkDeviceMemory mem{}; VkImageView view{}; };
struct Buffer { VkBuffer buf{}; VkDeviceMemory mem{}; void* map{}; uint64_t bytes{}; };

Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalize(Vec3 a) { return a * (1.0f / std::sqrt(dot(a, a))); }
void set4(float* o, Vec3 v, float w) { o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = w; }
}  // namespace

struct Renderer::Impl {
    GLFWwindow* window = nullptr;
    int offW = 0, offH = 0;
    VkInstance inst{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice phys{};
    VkPhysicalDeviceMemoryProperties memProps{};
    std::string name;
    uint8_t uuid[16]{};
    float tsPeriod = 1;
    uint32_t family = 0;
    VkDevice dev{};
    VkQueue queue{};

    VkSwapchainKHR swap{};
    std::vector<VkImage> swapImg;
    std::vector<VkImageView> swapView;
    std::vector<VkSemaphore> presentSem;   // one per swapchain image
    VkFormat outFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D out{}, in{};                // window size, internal size
    Area area;
    bool refit = true;                     // the images need the size of the area
    Image offscreen;
    bool vsync = true, dirty = true;
    float scale = 1.0f;

    Image color, normal, depth, ao, shadow;
    uint32_t shadowSize = 0;
    VkSampler linear{}, compare{};
    VkDescriptorSetLayout setLayout{};
    VkDescriptorPool pool{}, uiPool{};
    VkPipelineLayout layout{};
    Buffer colliders;
    uint32_t colliderVertices = 0;
    float colliderTop = 0;
    VkPipeline pCollider{}, pColliderShadow{};
    VkPipeline pGrain{}, pShadow{}, pFloor{}, pBox{}, pAo{}, pComposite{};
    VkPipeline pSkin{}, pSkinShadow{};

    struct PerFrame {
        VkCommandPool cmdPool{};
        VkCommandBuffer cmd{};
        VkFence fence{};
        VkSemaphore acquired{};
        VkDescriptorSet set{};
        int bound = -1;                    // the grain buffer in this set
        Buffer ubo;
        VkQueryPool query{};
        bool timed = false, scene = false, shadow = false;   // what it drew
    } fr[kFrames];
    Buffer shared[Sim::kSharedBuffers];    // with CUDA, for the picture shown and the next one: grains, surfaces, small grains
    int slot = 0;
    uint32_t imageIndex = 0;
#if GPU_SEMAPHORES
    VkSemaphore simSem{};
#endif
    float ms = 0;
    Cost cost;
    bool uiReady = false;
    FrameUbo lastView{};
    uint64_t lastRevision = 0;
    uint32_t grainLimit = 0;
    bool lastShowBox = false, redraw = true, redrawShadow = true;

    // -------------------------------------------------------- helpers
    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((bits >> i & 1) && (memProps.memoryTypes[i].propertyFlags & want) == want) return i;
        if (want & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            return memType(bits, want & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        fail("No suitable GPU memory type");
        return 0;
    }
    Buffer makeBuffer(uint64_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool exported) {
        const bool grains = usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;      // the app can go on with fewer of them
        Buffer b;
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, exported ? &ext : nullptr};
        ci.size = bytes;
        ci.usage = usage;
        const VkResult created = vkCreateBuffer(dev, &ci, nullptr, &b.buf);
        if (grains && (created == VK_ERROR_OUT_OF_DEVICE_MEMORY || created == VK_ERROR_OUT_OF_HOST_MEMORY))
            throw MemoryError("Windows could not create a graphics buffer. Close other apps or try fewer grains.");
        VK(created);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        ded.buffer = b.buf;
        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &ded};
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, exported ? (void*)&exp : nullptr};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType(mr.memoryTypeBits, props);
        const VkResult result = vkAllocateMemory(dev, &ai, nullptr, &b.mem);
        if (grains && (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY)) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            throw MemoryError("Windows could not reserve graphics memory. Close other apps or try fewer grains.");
        }
        VK(result);
        VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
        b.bytes = mr.size;
        return b;
    }
    bool exportable(VkBufferUsageFlags usage) const {
        VkPhysicalDeviceExternalBufferInfo info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        info.usage = usage;
        info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkExternalBufferProperties can{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info, &can);
        return can.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    }
    // Makes a buffer that the solver writes to. False if it couldn't fit
    bool share(Sim& sim, int slot, uint64_t bytes, VkBufferUsageFlags usage) {
        Buffer& b = shared[slot];
        const char* choice = GPU_SEMAPHORES ? nullptr : getenv("SAND_SHARE");
        if ((!choice || atoi(choice)) && (GPU_SEMAPHORES || exportable(usage))) {
            b = makeBuffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            auto get = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryWin32HandleKHR");
            VkMemoryGetWin32HandleInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
            gi.memory = b.mem;
            gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
            HANDLE h = nullptr;
            const VkResult given = get(dev, &gi, &h);
            if (GPU_SEMAPHORES) VK(given);
            if (given == VK_SUCCESS) {
                const bool ok = sim.importBuffer(slot, h, b.bytes);
                CloseHandle(h);
                if (ok) return true;
            }
            destroy(b);
        }
#if !GPU_SEMAPHORES
        // HIP doesn't say why, so this may be a driver that can't share it. Then every picture goes through system memory
        b = makeBuffer(bytes, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        if (sim.mirrorBuffer(slot, b.map, b.bytes)) return true;
        destroy(b);
#endif
        return false;
    }
#if !GPU_SEMAPHORES
    // Takes over what the solver has written, so that the caches of the GPU don't hold an earlier picture
    void acquire(VkCommandBuffer c, const View& v) {
        const int from[2] = {v.split ? kSplitSlot + v.grains : v.grains, kSkinSlot + v.grains};
        VkBufferMemoryBarrier2 b[2]{};
        uint32_t n = 0;
        for (int i = 0; i < 2; ++i) {
            if (!shared[from[i]].buf || (i && !v.skinIndices)) continue;
            b[n].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            b[n].dstStageMask = i ? VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
            b[n].dstAccessMask = i ? VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            b[n].srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            b[n].dstQueueFamilyIndex = family;
            if (shared[from[i]].map) {         // a copy in system memory never belonged to the solver
                b[n].srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                b[n].srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
                b[n].srcQueueFamilyIndex = b[n].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            }
            b[n].buffer = shared[from[i]].buf;
            b[n++].size = VK_WHOLE_SIZE;
        }
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.bufferMemoryBarrierCount = n;
        di.pBufferMemoryBarriers = b;
        vkCmdPipelineBarrier2(c, &di);
    }
#endif
    void destroy(Buffer& b) {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }
    static void checkImage(VkResult result) {
        if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY)
            throw MemoryError("Not enough memory for the display. Close other apps and try again.");
        VK(result);
    }
    VkImageView makeView(VkImage img, VkFormat fmt) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VkImageAspectFlags(fmt == kDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
        VkImageView v;
        checkImage(vkCreateImageView(dev, &vi, nullptr, &v));
        return v;
    }
    Image makeImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
        Image im;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = usage;
        checkImage(vkCreateImage(dev, &ci, nullptr, &im.image));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, im.image, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        try {
            VkDeviceMemory memory;
            checkImage(vkAllocateMemory(dev, &ai, nullptr, &memory));
            im.mem = memory;
            checkImage(vkBindImageMemory(dev, im.image, im.mem, 0));
            im.view = makeView(im.image, fmt);
        } catch (...) {
            destroy(im);
            throw;
        }
        return im;
    }
    void destroy(Image& i) {
        if (i.view) vkDestroyImageView(dev, i.view, nullptr);
        if (i.image) vkDestroyImage(dev, i.image, nullptr);
        if (i.mem) vkFreeMemory(dev, i.mem, nullptr);
        i = {};
    }
    static void barrier(VkCommandBuffer c, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                        VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = ss; b.srcAccessMask = sa; b.dstStageMask = ds; b.dstAccessMask = da;
        b.oldLayout = from; b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {aspect, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(c, &di);
    }

    // -------------------------------------------------------- setup
    void createDevice() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Granularity";
        app.apiVersion = VK_API_VERSION_1_3;
        std::vector<const char*> ext, layers;
        if (window) ext = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
        if (getenv("SANDSIM_VALIDATE")) layers.push_back("VK_LAYER_KHRONOS_validation");
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ii.pApplicationInfo = &app;
        ii.enabledExtensionCount = (uint32_t)ext.size();
        ii.ppEnabledExtensionNames = ext.data();
        ii.enabledLayerCount = (uint32_t)layers.size();
        ii.ppEnabledLayerNames = layers.data();
#ifdef SAND_AMD
        // On a PC with two GPUs, a layer of AMD's driver may only show the other one
        SetEnvironmentVariableA("DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1", "1");
#endif
        VK(vkCreateInstance(&ii, nullptr, &inst));
        if (window) VK(glfwCreateWindowSurface(inst, window, nullptr, &surface));

        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        int selected = 0;
        cudaDeviceProp gpu{};
        if (cudaGetDevice(&selected) != cudaSuccess || cudaGetDeviceProperties(&gpu, selected) != cudaSuccess)
            fail("Cannot connect to the " GPU_VENDOR " GPU. Update its driver.");
#ifdef SAND_AMD
        bool listed = false;
        std::string others;
#endif
        for (auto p : devs) {              // the one that simulates
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 pr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            vkGetPhysicalDeviceProperties2(p, &pr);
#ifdef SAND_AMD
            // HIP has another UUID for it, so this goes by the number that Windows gave it
            if (!id.deviceLUIDValid || memcmp(gpu.luid, id.deviceLUID, sizeof gpu.luid)) {
                others += (others.empty() ? "" : ", ") + std::string(pr.properties.deviceName);
                continue;
            }
            listed = true;
            if (pr.properties.apiVersion < VK_API_VERSION_1_3) continue;
#else
            if (pr.properties.vendorID != 0x10DE || pr.properties.apiVersion < VK_API_VERSION_1_3) continue;
            if (memcmp(gpu.uuid.bytes, id.deviceUUID, 16)) continue;
#endif
            phys = p;
            memcpy(uuid, id.deviceUUID, 16);
            name = pr.properties.deviceName;
            tsPeriod = pr.properties.limits.timestampPeriod;
            grainLimit = std::min(kMaxIndexedParticles, pr.properties.limits.maxStorageBufferRange / 16u);
            break;
        }
#ifdef SAND_AMD
        if (!listed) fatal("Vulkan cannot find the GPU of the simulation, %s. Reinstall its driver and restart Windows.\nVulkan only has: %s", gpu.name, others.empty() ? "none" : others.c_str());
#endif
        if (!phys) fail("The " GPU_VENDOR " GPU needs Vulkan 1.3. Update its driver and restart Windows.");
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> q(n);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, q.data());
        bool found = false;
        for (uint32_t i = 0; i < n && !found; ++i) {
            VkBool32 ok = !surface;
            if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &ok);
            if (ok && (q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { family = i; found = true; }
        }
        if (!found) fail("The " GPU_VENDOR " GPU cannot draw to this window");

        float prio = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        v13.dynamicRendering = v13.synchronization2 = v13.shaderDemoteToHelperInvocation = VK_TRUE;
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        v12.timelineSemaphore = v12.hostQueryReset = VK_TRUE;
        VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
        feat.features.independentBlend = VK_TRUE;
        std::vector<const char*> de = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME};
        if (GPU_SEMAPHORES) de.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
        if (window) de.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feat};
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = (uint32_t)de.size();
        di.ppEnabledExtensionNames = de.data();
        VK(vkCreateDevice(phys, &di, nullptr, &dev));
        vkGetDeviceQueue(dev, family, 0, &queue);
    }

    void bindGrains(PerFrame& f, int slot) {     // only while the GPU isn't using this frame
        if (f.bound == slot) return;
        f.bound = slot;
        VkDescriptorBufferInfo bi{shared[slot].buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = f.set;
        w.dstBinding = 1;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
    void createShared() {
#if GPU_SEMAPHORES
        VkExportSemaphoreCreateInfo ex{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        ex.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkSemaphoreTypeCreateInfo ty{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, &ex};
        ty.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ty};
        VK(vkCreateSemaphore(dev, &si, nullptr, &simSem));
#endif

        VkSamplerCreateInfo sa{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sa.magFilter = sa.minFilter = VK_FILTER_LINEAR;
        sa.addressModeU = sa.addressModeV = sa.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK(vkCreateSampler(dev, &sa, nullptr, &linear));
        sa.compareEnable = VK_TRUE;
        sa.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VK(vkCreateSampler(dev, &sa, nullptr, &compare));

        VkDescriptorSetLayoutBinding b[7]{};
        for (uint32_t i = 0; i < 7; ++i) {
            b[i].binding = i;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            b[i].descriptorType = descriptorType(i);
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 7;
        li.pBindings = b;
        VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &setLayout));
        VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFrames},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kFrames},
                                      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * kFrames}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = kFrames;
        pi.poolSizeCount = 3;
        pi.pPoolSizes = ps;
        VK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
        VkPushConstantRange pc{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Area)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &setLayout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        VK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout));

        for (auto& f : fr) {
            VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            cp.queueFamilyIndex = family;
            VK(vkCreateCommandPool(dev, &cp, nullptr, &f.cmdPool));
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool = f.cmdPool;
            ca.commandBufferCount = 1;
            VK(vkAllocateCommandBuffers(dev, &ca, &f.cmd));
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
            VK(vkCreateFence(dev, &fi, nullptr, &f.fence));
            VkSemaphoreCreateInfo s2{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VK(vkCreateSemaphore(dev, &s2, nullptr, &f.acquired));
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = 3;
            VK(vkCreateQueryPool(dev, &qp, nullptr, &f.query));
            f.ubo = makeBuffer(sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
            VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            da.descriptorPool = pool;
            da.descriptorSetCount = 1;
            da.pSetLayouts = &setLayout;
            VK(vkAllocateDescriptorSets(dev, &da, &f.set));
        }
    }
    static VkDescriptorType descriptorType(uint32_t binding) {
        return binding == 0   ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
               : binding == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                              : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }

    VkShaderModule shader(const char* file) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
#include "shader_table.h"
        if (!ci.pCode || ci.codeSize < 20 || ci.pCode[0] != 0x07230203)
            fatal("Damaged graphics resources. Download and extract Granularity again.");
        VkShaderModule m;
        VK(vkCreateShaderModule(dev, &ci, nullptr, &m));
        return m;
    }

    struct PipeDesc {
        const char *vs, *fs;
        std::vector<VkFormat> colors;
        bool depth = false;
        VkCompareOp op = VK_COMPARE_OP_GREATER;   // reversed depth: near = 1, far = 0
        bool depthWrite = true, blend = false;
        enum { None, Mesh, Skin } input = None;
        VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    };
    VkPipeline pipeline(const PipeDesc& p) {
        VkShaderModule vs = shader(p.vs), fs = shader(p.fs);
        VkPipelineShaderStageCreateInfo st[2]{};
        for (int i = 0; i < 2; ++i) {
            st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
            st[i].module = i ? fs : vs;
            st[i].pName = "main";
        }
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        const VkVertexInputBindingDescription binding{0, p.input == PipeDesc::Skin ? (uint32_t)sizeof(SkinVertex) : (uint32_t)sizeof(Vec3),
                                                      VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attributes[5] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R16G16_SNORM, offsetof(SkinVertex, normal)},
            {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(SkinVertex, color)},
            {3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(SkinVertex, rest)},
            {4, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(SkinVertex, paint)}};
        if (p.input) {
            vi.vertexBindingDescriptionCount = 1;
            vi.vertexAttributeDescriptionCount = p.input == PipeDesc::Skin ? 5 : 1;
            vi.pVertexBindingDescriptions = &binding;
            vi.pVertexAttributeDescriptions = attributes;
        }
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = p.topo;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = p.depth;
        ds.depthWriteEnable = p.depth && p.depthWrite;
        ds.depthCompareOp = p.op;
        std::vector<VkPipelineColorBlendAttachmentState> at(p.colors.size());
        for (size_t i = 0; i < at.size(); ++i) {
            at[i].colorWriteMask = p.blend && i ? 0 : 0xf;
            at[i].blendEnable = p.blend;
            at[i].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            at[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            at[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = (uint32_t)at.size();
        cb.pAttachments = at.data();
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = (uint32_t)p.colors.size();
        ri.pColorAttachmentFormats = p.colors.data();
        ri.depthAttachmentFormat = p.depth ? kDepth : VK_FORMAT_UNDEFINED;
        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gi.stageCount = 2;
        gi.pStages = st;
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vp;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pDepthStencilState = &ds;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &dy;
        gi.layout = layout;
        VkPipeline result;
        VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gi, nullptr, &result));
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        return result;
    }
    void createPipelines() {
        pGrain = pipeline({.vs = "grain.vert.spv", .fs = "grain.frag.spv", .colors = {kColor, kNormal}, .depth = true});
        pCollider = pipeline({.vs = "collider.vert.spv", .fs = "collider.frag.spv", .colors = {kColor, kNormal},
                              .depth = true, .input = PipeDesc::Mesh});
        pColliderShadow = pipeline({.vs = "collider_shadow.vert.spv", .fs = "collider_shadow.frag.spv",
                                    .colors = {}, .depth = true, .op = VK_COMPARE_OP_LESS, .input = PipeDesc::Mesh});
        pSkin = pipeline({.vs = "skin.vert.spv", .fs = "skin.frag.spv", .colors = {kColor, kNormal}, .depth = true,
                          .input = PipeDesc::Skin});
        pSkinShadow = pipeline({.vs = "skin_shadow.vert.spv", .fs = "collider_shadow.frag.spv", .colors = {}, .depth = true,
                                .op = VK_COMPARE_OP_LESS, .input = PipeDesc::Skin});
        pFloor = pipeline({.vs = "floor.vert.spv", .fs = "floor.frag.spv", .colors = {kColor, kNormal}, .depth = true});
        pBox = pipeline({.vs = "box.vert.spv", .fs = "box.frag.spv", .colors = {kColor, kNormal}, .depth = true,
                         .depthWrite = false, .blend = true, .topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST});
        pShadow = pipeline({.vs = "shadow.vert.spv", .fs = "shadow.frag.spv", .colors = {}, .depth = true,
                            .op = VK_COMPARE_OP_LESS});
        pAo = pipeline({.vs = "full.vert.spv", .fs = "ao.frag.spv", .colors = {kAo}});
        pComposite = pipeline({.vs = "full.vert.spv", .fs = "composite.frag.spv", .colors = {outFormat}});
    }

    void initUi() {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pi.maxSets = 16;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VK(vkCreateDescriptorPool(dev, &pi, nullptr, &uiPool));
        ImGui_ImplVulkan_InitInfo ii{};
        ii.ApiVersion = VK_API_VERSION_1_3;
        ii.Instance = inst;
        ii.PhysicalDevice = phys;
        ii.Device = dev;
        ii.QueueFamily = family;
        ii.Queue = queue;
        ii.DescriptorPool = uiPool;
        ii.MinImageCount = 2;
        ii.ImageCount = 3;
        ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        ii.UseDynamicRendering = true;
        ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &outFormat;
        ii.CheckVkResultFn = [](VkResult r) { vkCheck(r, "imgui", 0); };
        uiReady = ImGui_ImplVulkan_Init(&ii);
    }

    // -------------------------------------------------------- size-dependent
    void destroySized() {
        for (auto v : swapView) vkDestroyImageView(dev, v, nullptr);
        swapView.clear();
        destroy(offscreen);
    }
    // The semaphores go after it, because an idle device doesn't mean that the last picture is on the window yet
    void destroySwap(VkSwapchainKHR old) {
        if (old) vkDestroySwapchainKHR(dev, old, nullptr);
        for (auto s : presentSem) vkDestroySemaphore(dev, s, nullptr);
        presentSem.clear();
    }
    Area shown() const { return area.width > 0 && area.height > 0 ? area : Area{0, 0, (float)out.width, (float)out.height}; }
    bool resize() {
        vkDeviceWaitIdle(dev);
        if (window) {
            VkSurfaceCapabilitiesKHR cap;
            VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &cap));
            if (!cap.currentExtent.width || !cap.currentExtent.height) return false;
            destroySized();
            out = cap.currentExtent;
            uint32_t n = 0;
            vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &n, nullptr);
            std::vector<VkPresentModeKHR> modes(n);
            vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &n, modes.data());
            auto has = [&](VkPresentModeKHR m) { return std::find(modes.begin(), modes.end(), m) != modes.end(); };
            VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
            ci.surface = surface;
            ci.minImageCount = std::max(3u, cap.minImageCount);
            if (cap.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, cap.maxImageCount);
            ci.imageFormat = outFormat;
            ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
            ci.imageExtent = out;
            ci.imageArrayLayers = 1;
            ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            ci.preTransform = cap.currentTransform;
            ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
            ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
            if (!vsync && has(VK_PRESENT_MODE_IMMEDIATE_KHR)) ci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
            if (!vsync && has(VK_PRESENT_MODE_MAILBOX_KHR)) ci.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
            ci.clipped = VK_TRUE;
            ci.oldSwapchain = swap;
            VkSwapchainKHR old = swap;
            VK(vkCreateSwapchainKHR(dev, &ci, nullptr, &swap));
            destroySwap(old);
            VK(vkGetSwapchainImagesKHR(dev, swap, &n, nullptr));
            swapImg.resize(n);
            VK(vkGetSwapchainImagesKHR(dev, swap, &n, swapImg.data()));
            for (auto i : swapImg) {
                swapView.push_back(makeView(i, outFormat));
                VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                VkSemaphore s;
                VK(vkCreateSemaphore(dev, &si, nullptr, &s));
                presentSem.push_back(s);
            }
        } else {
            destroySized();
            out = {(uint32_t)offW, (uint32_t)offH};
            offscreen = makeImage(out.width, out.height, outFormat,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        }
        dirty = false;
        return true;
    }
    // The images that the scene is drawn to, before it goes on the window
    void fit() {
        const Area a = shown();
        const VkExtent2D size{std::max(1u, (uint32_t)(a.width * scale)), std::max(1u, (uint32_t)(a.height * scale))};
        if (size.width == in.width && size.height == in.height) refit = false;
        if (!refit) return;
        refit = false;
        vkDeviceWaitIdle(dev);
        lastRevision = 0;                 // draw it all again
        in = size;
        for (Image* i : {&color, &normal, &depth, &ao}) destroy(*i);
        const VkImageUsageFlags ca = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        color = makeImage(in.width, in.height, kColor, ca);
        normal = makeImage(in.width, in.height, kNormal, ca);
        ao = makeImage(in.width, in.height, kAo, ca);
        depth = makeImage(in.width, in.height, kDepth,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        bindTargets();
    }
    void bindTargets() {
        for (auto& f : fr) {
            f.bound = 0;
            VkDescriptorBufferInfo bi[2] = {{f.ubo.buf, 0, VK_WHOLE_SIZE}, {shared[0].buf, 0, VK_WHOLE_SIZE}};
            const VkImageLayout ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorImageInfo im[5] = {{compare, shadow.view, ro}, {linear, color.view, ro},
                                           {linear, depth.view, ro}, {linear, normal.view, ro}, {linear, ao.view, ro}};
            VkWriteDescriptorSet w[7]{};
            for (uint32_t i = 0; i < 7; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = f.set;
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
                w[i].descriptorType = descriptorType(i);
                if (i < 2) w[i].pBufferInfo = &bi[i];
                else w[i].pImageInfo = &im[i - 2];
            }
            vkUpdateDescriptorSets(dev, 7, w, 0, nullptr);
        }
    }

    // -------------------------------------------------------- frame
    void wait(PerFrame& f) {
        VK(vkWaitForFences(dev, 1, &f.fence, VK_TRUE, UINT64_MAX));
        if (!f.timed) return;
        f.timed = false;
        uint64_t t[3];
        if (vkGetQueryPoolResults(dev, f.query, 0, 3, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
        auto took = [&](int from, int to) { return (t[to] - t[from]) * tsPeriod * 1e-6f; };
        ms = took(0, 2);
        if (f.shadow) cost.shadow = took(0, 1);
        if (f.scene) cost.scene = took(1, 2);
    }
    void updateView(const View& v) {
        FrameUbo u{};
        const float nearZ = 0.02f, ty = std::tan(v.fovY * 0.5f), tx = ty * shown().width / shown().height;
        // Reversed infinite projection: clip = (x/tx, -y/ty, near, z)
        Vec3 rx = v.right * (1 / tx), ry = v.up * (-1 / ty);
        auto put = [](float* m, int row, Vec3 a, float w) { m[row] = a.x; m[4 + row] = a.y; m[8 + row] = a.z; m[12 + row] = w; };
        put(u.viewProj, 0, rx, -dot(rx, v.eye));
        put(u.viewProj, 1, ry, -dot(ry, v.eye));
        put(u.viewProj, 2, {0, 0, 0}, nearZ);
        put(u.viewProj, 3, v.fwd, -dot(v.fwd, v.eye));

        // Light from far away, fitted around everything that can cast a shadow. Grains can roll and fly very far,
        // so only the scene box is evenly sharp, with some room around it, and the rest is squeezed in. Every
        // collider is in the box. It has to be, because shadowPlace() would bend its large triangles elsewhere.
        const float roomy = 0.25f * v.rMax * shadowSize;
        Vec3 L = normalize({0.45f, 0.85f, 0.35f}), lu = normalize(cross(L, {0, 0, 1})), lv = cross(lu, L);
        const Vec3 axes[3] = {lu, lv, L * -1.0f};
        const Vec3 castMax = {v.castMax.x, std::max(v.castMax.y, colliderTop), v.castMax.z};
        const Vec3 boxMax = {v.boxMax.x, std::min(castMax.y, v.boxMax.y), v.boxMax.z};
        for (int k = 0; k < 3; ++k) {
            auto span = [&](Vec3 a, Vec3 b, float& lo, float& hi) {
                lo = 1e9f, hi = -1e9f;
                for (int i = 0; i < 8; ++i) {
                    Vec3 c = {i & 1 ? b.x : a.x, i & 2 ? b.y : a.y, i & 4 ? b.z : a.z};
                    lo = std::min(lo, dot(c, axes[k]));
                    hi = std::max(hi, dot(c, axes[k]));
                }
            };
            float lo, hi;
            span(v.castMin, castMax, lo, hi);
            lo -= 0.05f;
            hi += 0.05f;
            if (k == 2) {
                put(u.light.view, 2, axes[2] * (1 / (hi - lo)), -lo / (hi - lo));
                u.light.texel[2] = 1 / (hi - lo);
                break;
            }
            float from, to;
            span(v.boxMin, boxMax, from, to);
            const float spare = std::max(0.0f, (roomy - (to - from)) * 0.5f);
            from = std::max(lo, from - spare);
            to = std::min(hi, to + spare);
            const float middle = 0.5f * (from + to), half = 0.5f * (to - from);
            auto place = [&](float at) {           // matches shadowPlace()
                const float s = (at - middle) / half, a = std::max(std::abs(s), 1.0f);
                return s / a * (3 - 2 / std::sqrt(a));
            };
            const float first = place(lo), last = place(hi);
            put(u.light.view, k, axes[k] * (1 / half), -middle / half);
            u.light.fit[k] = 2 / (last - first);
            u.light.fit[2 + k] = -(last + first) / (last - first);
            u.light.texel[k] = half * (last - first) / shadowSize;
        }
        put(u.light.view, 3, {0, 0, 0}, 1);

        set4(u.camPos, v.eye, nearZ);
        set4(u.camRight, v.right, tx);
        set4(u.camUp, v.up, ty);
        set4(u.camFwd, v.fwd, 0);
        set4(u.toLight, L, v.ao);
        set4(u.boxMin, v.boxMin, v.rMax);
        set4(u.boxMax, v.boxMax, 0);
        u.viewSize[0] = (float)in.width;
        u.viewSize[1] = (float)in.height;
        u.viewSize[2] = 1.0f / in.width;
        u.viewSize[3] = 1.0f / in.height;
        set4(u.ball, v.ball, v.ballRadius);
        memcpy(fr[slot].ubo.map, &u, sizeof u);
        // The scene attachments are shared across frame slots. When the
        // simulation is asleep or paused, only composite them and draw the UI.
        // Shadows don't depend on the camera, so orbiting can reuse them.
        const bool moved = !lastRevision || lastRevision != v.particleRevision;
        redraw = moved || lastShowBox != v.showBox || memcmp(&lastView, &u, sizeof u);
        redrawShadow = moved || memcmp(&lastView.light, &u.light, sizeof u.light) ||
                       memcmp(lastView.ball, u.ball, sizeof u.ball);
        lastView = u;
        lastRevision = v.particleRevision;
        lastShowBox = v.showBox;
    }

    static VkRenderingAttachmentInfo attach(VkImageView view, VkAttachmentLoadOp load, VkClearValue cv = {}) {
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = view;
        a.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        a.loadOp = load;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.clearValue = cv;
        return a;
    }
    static void beginPass(VkCommandBuffer c, VkExtent2D e, const std::vector<VkRenderingAttachmentInfo>& col,
                          const VkRenderingAttachmentInfo* dep) {
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = e;
        ri.layerCount = 1;
        ri.colorAttachmentCount = (uint32_t)col.size();
        ri.pColorAttachments = col.data();
        ri.pDepthAttachment = dep;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0, 0, (float)e.width, (float)e.height, 0, 1};
        VkRect2D sc{{0, 0}, e};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
    }

    void record(VkCommandBuffer c, const View& v, ImDrawData* ui) {
        constexpr auto UND = VK_IMAGE_LAYOUT_UNDEFINED, ATT = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                       RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        constexpr VkImageAspectFlags COL = VK_IMAGE_ASPECT_COLOR_BIT, DEP = VK_IMAGE_ASPECT_DEPTH_BIT;
        constexpr VkPipelineStageFlags2 sCol = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                        sFrag = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                        sDep = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        constexpr VkAccessFlags2 aCol = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
                                 aRead = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                 aDep = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        constexpr auto CLEAR = VK_ATTACHMENT_LOAD_OP_CLEAR;
        auto toAttach = [&](Image& i, bool dep) {
            if (dep) barrier(c, i.image, DEP, UND, ATT, sFrag | sDep, aDep, sDep, aDep);
            else barrier(c, i.image, COL, UND, ATT, sFrag | sCol, aCol, sCol, aCol);
        };
        auto toRead = [&](Image& i, bool dep) {
            if (dep) barrier(c, i.image, DEP, ATT, RO, sDep, aDep, sFrag, aRead);
            else barrier(c, i.image, COL, ATT, RO, sCol, aCol, sFrag, aRead);
        };
        auto bind = [&](VkPipeline p) { vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, p); };
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &fr[slot].set, 0, nullptr);
#if !GPU_SEMAPHORES
        if (redraw || redrawShadow) acquire(c, v);
#endif

        auto drawColliders = [&](VkPipeline pipeline) {
            if (!colliderVertices) return;
            bind(pipeline);
            VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(c, 0, 1, &colliders.buf, &offset);
            vkCmdDraw(c, colliderVertices, 1, 0, 0);
        };
        auto drawSkins = [&](VkPipeline pipeline) {
            if (!v.skinIndices) return;
            bind(pipeline);
            VkDeviceSize offset = 0;
            const VkBuffer b = shared[kSkinSlot + v.grains].buf;
            vkCmdBindVertexBuffers(c, 0, 1, &b, &offset);
            vkCmdBindIndexBuffer(c, b, v.skinVertices * sizeof(SkinVertex), VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(c, v.skinIndices, 1, 0, 0, 0);
        };
        VkClearValue zero{};
        if (redrawShadow) {
            toAttach(shadow, true);
            VkClearValue far1{};
            far1.depthStencil.depth = 1;
            auto sd = attach(shadow.view, CLEAR, far1);
            beginPass(c, {shadowSize, shadowSize}, {}, &sd);
            drawColliders(pColliderShadow);
            drawSkins(pSkinShadow);
            bind(pShadow);
            vkCmdDraw(c, v.count * 3, 1, 0, 0);
            if (v.ballRadius > 0) vkCmdDraw(c, 3, 1, 0, 1);
            vkCmdEndRendering(c);
            toRead(shadow, true);
        }
        vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fr[slot].query, 1);
        if (redraw) {
            VkClearValue far0{}, sky{};
            sky.color = {{0.11f, 0.13f, 0.16f, 1}};   // kSky in frame.glsl
            toAttach(color, false);
            toAttach(normal, false);
            toAttach(depth, true);
            auto md = attach(depth.view, CLEAR, far0);
            beginPass(c, in, {attach(color.view, CLEAR, sky), attach(normal.view, CLEAR, zero)}, &md);
            bind(pGrain);
            vkCmdDraw(c, v.count * 3, 1, 0, 0);
            if (v.ballRadius > 0) vkCmdDraw(c, 3, 1, 0, 1);
            drawSkins(pSkin);
            drawColliders(pCollider);
            bind(pFloor);
            vkCmdDraw(c, 6, 1, 0, 0);
            if (v.showBox) {
                bind(pBox);
                vkCmdDraw(c, 24, 1, 0, 0);
            }
            vkCmdEndRendering(c);
            toRead(color, false);
            toRead(normal, false);
            toRead(depth, true);

            toAttach(ao, false);
            beginPass(c, in, {attach(ao.view, VK_ATTACHMENT_LOAD_OP_DONT_CARE)}, nullptr);
            bind(pAo);
            vkCmdDraw(c, 3, 1, 0, 0);
            vkCmdEndRendering(c);
            toRead(ao, false);
        }

        VkImage target = window ? swapImg[imageIndex] : offscreen.image;
        barrier(c, target, COL, UND, ATT, sCol, 0, sCol, aCol);
        VkClearValue around{};
        around.color = {{0.08f, 0.08f, 0.082f, 1}};
        beginPass(c, out, {attach(window ? swapView[imageIndex] : offscreen.view, CLEAR, around)}, nullptr);
        bind(pComposite);
        const Area a = shown();
        auto inside = [](float at, uint32_t end) { return (int32_t)std::clamp(std::lround(at), 0l, (long)end); };
        const VkOffset2D from{inside(a.x, out.width), inside(a.y, out.height)};
        const VkRect2D part{from, {uint32_t(inside(a.x + a.width, out.width) - from.x), uint32_t(inside(a.y + a.height, out.height) - from.y)}};
        vkCmdSetScissor(c, 0, 1, &part);
        vkCmdPushConstants(c, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof a, &a);
        vkCmdDraw(c, 3, 1, 0, 0);
        if (ui && uiReady) ImGui_ImplVulkan_RenderDrawData(ui, c);
        vkCmdEndRendering(c);
        if (window) barrier(c, target, COL, ATT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, sCol, aCol, VK_PIPELINE_STAGE_2_NONE, 0);
        else barrier(c, target, COL, ATT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sCol, aCol,
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
};

Renderer::Renderer(GLFWwindow* window, int width, int height) : d(new Impl) {
    d->window = window;
    d->offW = width;
    d->offH = height;
    d->createDevice();
    d->createShared();
    d->createPipelines();
    d->initUi();
}
Renderer::~Renderer() {
    Impl& m = *d;
    vkDeviceWaitIdle(m.dev);
    if (m.uiReady) ImGui_ImplVulkan_Shutdown();
    m.destroySized();
    for (Image* i : {&m.color, &m.normal, &m.depth, &m.ao}) m.destroy(*i);
    m.destroy(m.shadow);
    m.destroySwap(m.swap);
    for (auto& f : m.fr) {
        m.destroy(f.ubo);
        vkDestroyCommandPool(m.dev, f.cmdPool, nullptr);
        vkDestroyFence(m.dev, f.fence, nullptr);
        vkDestroySemaphore(m.dev, f.acquired, nullptr);
        vkDestroyQueryPool(m.dev, f.query, nullptr);
    }
    m.destroy(m.colliders);
    for (auto& b : m.shared) m.destroy(b);
    for (auto p : {m.pCollider, m.pColliderShadow, m.pSkin, m.pSkinShadow, m.pGrain, m.pShadow, m.pFloor, m.pBox, m.pAo, m.pComposite}) vkDestroyPipeline(m.dev, p, nullptr);
    vkDestroyPipelineLayout(m.dev, m.layout, nullptr);
    vkDestroyDescriptorPool(m.dev, m.pool, nullptr);
    vkDestroyDescriptorPool(m.dev, m.uiPool, nullptr);
    vkDestroyDescriptorSetLayout(m.dev, m.setLayout, nullptr);
    vkDestroySampler(m.dev, m.linear, nullptr);
    vkDestroySampler(m.dev, m.compare, nullptr);
#if GPU_SEMAPHORES
    vkDestroySemaphore(m.dev, m.simSem, nullptr);
#endif
    vkDestroyDevice(m.dev, nullptr);
    if (m.surface) vkDestroySurfaceKHR(m.inst, m.surface, nullptr);
    vkDestroyInstance(m.inst, nullptr);
    delete d;
}

const uint8_t* Renderer::deviceUuid() const { return d->uuid; }
const char* Renderer::deviceName() const { return d->name.c_str(); }
float Renderer::gpuMs() const { return d->ms; }
void Renderer::setVsync(bool on) { if (on != d->vsync) { d->vsync = on; d->dirty = true; } }
void Renderer::setScale(float s) { if (s != d->scale) { d->scale = s; d->refit = true; } }
void Renderer::setArea(const Area& a, bool settled) { d->area = a; d->refit |= settled; }

uint32_t Renderer::grainLimit() const { return d->grainLimit; }
void Renderer::prepareShadows(uint32_t size) {
    if (d->shadow.image && d->shadowSize == size) return;
    // A startup retry needs the space back first. During playback keep the working
    // map until its replacement is ready, in case the larger one doesn't fit.
    const bool live = d->color.view != VK_NULL_HANDLE;
    if (!live) d->destroy(d->shadow);
    Image next = d->makeImage(size, size, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    if (live) {
        finish();
        d->destroy(d->shadow);
    }
    d->shadow = next;
    d->shadowSize = size;
    if (live) d->bindTargets();
    d->lastRevision = 0;
}
void Renderer::finish() { VK(vkDeviceWaitIdle(d->dev)); }
void Renderer::closeWindow() {
    if (!d->window) return;
    finish();
    d->destroySized();
    d->destroySwap(d->swap);
    d->swap = VK_NULL_HANDLE;
}

void Renderer::setColliders(const std::vector<Vec3>& triangles) {
    if (triangles.empty() && !d->colliderVertices) return;
    finish();
    d->destroy(d->colliders);
    d->lastRevision = 0;
    d->colliderVertices = 0;
    d->colliderTop = 0;
    if (triangles.empty()) return;
    const size_t bytes = triangles.size() * sizeof(Vec3);
    d->colliders = d->makeBuffer(bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
    memcpy(d->colliders.map, triangles.data(), bytes);
    d->colliderVertices = uint32_t(triangles.size());
    for (const Vec3& p : triangles) d->colliderTop = std::max(d->colliderTop, p.y);
}

void Renderer::resizeGrains(Sim& sim, uint32_t count) {
    release(sim, 0);
    d->lastRevision = 0;
    try {
        for (int i = 0; i < kFrames; ++i)
            if (!d->share(sim, i, uint64_t(count) * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
                throw MemoryError("Not enough graphics memory to draw this many grains.");
    } catch (...) {
        release(sim, 0);
        throw;
    }
}

bool Renderer::reserve(Sim& sim, int slot, uint64_t bytes) {
    Buffer& b = d->shared[slot];
    if (bytes <= b.bytes) return true;
    sim.finish();
    finish();
    sim.detachBuffer(slot);
    d->destroy(b);
    for (auto& f : d->fr) if (f.bound == slot) f.bound = -1;
    try {
        return d->share(sim, slot, bytes + bytes / 2, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    } catch (const std::runtime_error&) { return false; }
}
void Renderer::release(Sim& sim, int slot) {
    if (!d->shared[slot].buf && !d->shared[slot + 1].buf) return;
    sim.finish();
    finish();
    for (int i = slot; i < slot + kFrames; ++i) {
        sim.detachBuffer(i);
        d->destroy(d->shared[i]);
        for (auto& f : d->fr) if (f.bound == i) f.bound = -1;
    }
}
uint64_t Renderer::sharedBytes(int slot) const { return d->shared[slot].bytes + d->shared[slot + 1].bytes; }

bool Renderer::copies() const { return std::any_of(d->shared, std::end(d->shared), [](const Buffer& b) { return b.map; }); }

#if GPU_SEMAPHORES
void* Renderer::semaphoreHandle() {
    auto get = (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(d->dev, "vkGetSemaphoreWin32HandleKHR");
    VkSemaphoreGetWin32HandleInfoKHR gi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    gi.semaphore = d->simSem;
    gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE h;
    VK(get(d->dev, &gi, &h));
    return h;
}
#endif

void Renderer::waitDrawn() { d->wait(d->fr[(d->slot + kFrames - 1) % kFrames]); }
Renderer::Cost Renderer::cost() const { return d->cost; }
int Renderer::beginFrame() {
    Impl& m = *d;
    auto& f = m.fr[m.slot];
    m.wait(f);
    for (;;) {
        if (m.dirty && !m.resize()) return -1;
        if (!m.window) break;
        VkResult r = vkAcquireNextImageKHR(m.dev, m.swap, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &m.imageIndex);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) { m.dirty = true; continue; }
        VK(r);
        break;
    }
    return m.slot;
}

void Renderer::draw(const View& v, uint64_t simValue, ImDrawData* ui) {
    Impl& m = *d;
    auto& f = m.fr[m.slot];
    m.fit();
    m.bindGrains(f, v.split ? kSplitSlot + v.grains : v.grains);
    m.updateView(v);
    VK(vkResetFences(m.dev, 1, &f.fence));
    VK(vkResetCommandPool(m.dev, f.cmdPool, 0));
    vkResetQueryPool(m.dev, f.query, 0, 3);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(f.cmd, &bi));
    vkCmdWriteTimestamp2(f.cmd, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, f.query, 0);   // after the simulation wait
    m.record(f.cmd, v, ui);
    vkCmdWriteTimestamp2(f.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, f.query, 2);
    VK(vkEndCommandBuffer(f.cmd));
    f.timed = true;
    f.scene = m.redraw;
    f.shadow = m.redrawShadow;

    VkSemaphoreSubmitInfo wait[2]{}, sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    for (auto& w : wait) w.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
#if GPU_SEMAPHORES
    wait[0].semaphore = m.simSem;
    wait[0].value = simValue;
    wait[0].stageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
#endif
    wait[1].semaphore = f.acquired;
    wait[1].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = f.cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = GPU_SEMAPHORES + (m.window ? 1 : 0);
    si.pWaitSemaphoreInfos = wait + 1 - GPU_SEMAPHORES;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    if (m.window) {
        sig.semaphore = m.presentSem[m.imageIndex];
        sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        si.signalSemaphoreInfoCount = 1;
        si.pSignalSemaphoreInfos = &sig;
    }
    VK(vkQueueSubmit2(m.queue, 1, &si, f.fence));
    if (m.window) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &m.presentSem[m.imageIndex];
        pi.swapchainCount = 1;
        pi.pSwapchains = &m.swap;
        pi.pImageIndices = &m.imageIndex;
        VkResult r = vkQueuePresentKHR(m.queue, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) m.dirty = true;
        else VK(r);
    }
    m.slot = (m.slot + 1) % kFrames;
}

bool Renderer::savePng(const std::string& path) {
    Impl& m = *d;
    if (m.window) return false;
    vkDeviceWaitIdle(m.dev);
    const uint32_t w = m.out.width, h = m.out.height;
    // The encoder repeatedly reads pixels. The first host-visible heap on
    // discrete GPUs is often write-combined and extremely slow for CPU reads.
    Buffer b = m.makeBuffer((uint64_t)w * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false);
    auto& f = m.fr[m.slot];
    VK(vkResetCommandPool(m.dev, f.cmdPool, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(f.cmd, &bi));
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(f.cmd, m.offscreen.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.buf, 1, &r);
    VK(vkEndCommandBuffer(f.cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.cmd;
    VK(vkQueueSubmit(m.queue, 1, &si, VK_NULL_HANDLE));
    vkQueueWaitIdle(m.queue);
    uint8_t* px = (uint8_t*)b.map;
    for (size_t i = 0; i < (size_t)w * h; ++i) { std::swap(px[4 * i], px[4 * i + 2]); px[4 * i + 3] = 255; }
    bool ok = stbi_write_png(path.c_str(), w, h, 4, px, w * 4) != 0;
    m.destroy(b);
    return ok;
}
