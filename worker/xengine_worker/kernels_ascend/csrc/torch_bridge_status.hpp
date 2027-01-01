// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Launch-status propagation and CANN binary-registration tracking for
// `libxengine_ascend_ops.so` (#160).
//
// CANN's generated `host_stub.cpp` calls `RegisterAscendBinary` during library
// load (`__attribute__((constructor))`). When registration fails (e.g. `.so`
// loaded without an ACL context -> ret 107000, or wrong SoC -> registration
// skipped), the generated `aclrtlaunch_*` wrapper prints `[ERROR]` and returns
// `0`. Linking with `-Wl,--wrap=RegisterAscendBinary` lets `xengine_finalize_launch_rc`
// turn those silent null-handle launches into explicit non-zero ACL error codes
// without modifying system CANN templates.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include "acl/acl.h"

namespace xengine_ascend_status {

constexpr uint32_t kLaunchStatusAbiVersion = 2u;
constexpr uint32_t kErrContextNull = 107002u;
constexpr uint32_t kErrInvalidHandle = 107000u;

inline std::atomic<uint32_t>& register_error() {
    static std::atomic<uint32_t> g_err{0u};
    return g_err;
}

inline std::atomic<uint32_t>& register_ok_count() {
    static std::atomic<uint32_t> g_ok{0u};
    return g_ok;
}

inline uint32_t finalize_launch_rc(uint32_t rc) {
    if (rc != 0u) {
        return rc;
    }
    uint32_t reg_err = register_error().load(std::memory_order_relaxed);
    if (reg_err != 0u) {
        return reg_err;
    }
    if (register_ok_count().load(std::memory_order_relaxed) == 0u) {
        return kErrContextNull;
    }
    return 0u;
}

// Match c10_npu::NPUStream Itanium/aarch64 ABI (uint64_t c10::Stream + user-declared destructor
// causing indirect return via x8 on aarch64).
struct XengineNpuStreamAbi {
    uint64_t stream_;
    ~XengineNpuStreamAbi() {}
};

struct XengineTorchNpuTaskQ {
    using RunOpApiV2Fn = void (*)(const std::string&, const std::function<int()>&, bool);
    using GetCurStreamFn = XengineNpuStreamAbi (*)(int8_t);
    using StreamNoWaitFn = void* (*)(const XengineNpuStreamAbi*, bool);

    RunOpApiV2Fn run_v2 = nullptr;
    GetCurStreamFn get_cur = nullptr;
    StreamNoWaitFn stream_nowait = nullptr;
    std::atomic<bool> ready{false};
    std::mutex init_mu;

    bool ensure_ready() {
        if (ready.load(std::memory_order_acquire)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(init_mu);
        if (ready.load(std::memory_order_relaxed)) {
            return true;
        }
        void* handle = dlopen("libtorch_npu.so", RTLD_NOLOAD | RTLD_LAZY);
        if (!handle) {
            handle = RTLD_DEFAULT;
        }
        auto r2 = reinterpret_cast<RunOpApiV2Fn>(dlsym(
            handle,
            "_ZN6at_npu6native9OpCommand10RunOpApiV2ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt8functionIFivEEb"));
        auto gc = reinterpret_cast<GetCurStreamFn>(
            dlsym(handle, "_ZN7c10_npu19getCurrentNPUStreamEa"));
        auto sn = reinterpret_cast<StreamNoWaitFn>(
            dlsym(handle, "_ZNK7c10_npu9NPUStream6streamEb"));
        if (r2 != nullptr && gc != nullptr && sn != nullptr) {
            run_v2 = r2;
            get_cur = gc;
            stream_nowait = sn;
            ready.store(true, std::memory_order_release);
            return true;
        }
        return false;
    }
};

inline XengineTorchNpuTaskQ& torch_npu_taskq() {
    static XengineTorchNpuTaskQ kTq;
    return kTq;
}

template <typename Fn>
inline uint32_t dispatch_async_impl(const std::string& op_name, Fn&& fn) {
    auto& tq = torch_npu_taskq();
    if (tq.ensure_ready()) {
        uint32_t reg_rc = finalize_launch_rc(0u);
        if (reg_rc != 0u) {
            return reg_rc;
        }
        XengineNpuStreamAbi ns = tq.get_cur(-1);
        aclrtStream s = reinterpret_cast<aclrtStream>(tq.stream_nowait(&ns, false));
        tq.run_v2(
            op_name,
            [fn = std::forward<Fn>(fn), s]() -> int {
                return static_cast<int>(fn(s));
            },
            false);
        return 0u;
    }
    return fn(nullptr);
}

inline uint32_t record_register_binary_result(uint32_t ret, void** handle) {
    if (ret != 0u) {
        uint32_t expected = 0u;
        register_error().compare_exchange_strong(expected, ret, std::memory_order_relaxed);
    } else if (handle != nullptr && *handle != nullptr) {
        register_ok_count().fetch_add(1u, std::memory_order_relaxed);
    } else {
        uint32_t expected = 0u;
        register_error().compare_exchange_strong(
            expected, kErrInvalidHandle, std::memory_order_relaxed);
    }
    return ret;
}

}  // namespace xengine_ascend_status

extern "C" uint32_t __real_RegisterAscendBinary(
    const char* fileBuf, size_t fileSize, uint32_t type, void** handle);

#define XENGINE_CHECK_ACL(acl_expr)                                                 \
    do {                                                                            \
        uint32_t _xe_acl_rc = static_cast<uint32_t>(acl_expr);                      \
        if (_xe_acl_rc != 0u) {                                                     \
            return _xe_acl_rc;                                                      \
        }                                                                           \
    } while (0)

#define XENGINE_RETURN_LAUNCH(launch_expr)                                          \
    return xengine_ascend_status::finalize_launch_rc(                               \
        static_cast<uint32_t>(launch_expr))

#define XENGINE_CHECK_LAUNCH(launch_expr)                                           \
    do {                                                                            \
        uint32_t _xe_rc = xengine_ascend_status::finalize_launch_rc(                \
            static_cast<uint32_t>(launch_expr));                                    \
        if (_xe_rc != 0u) {                                                         \
            return _xe_rc;                                                          \
        }                                                                           \
    } while (0)

#define XENGINE_DISPATCH_STREAM(stream_ptr, op_name_lit, lambda_body)               \
    ((stream_ptr) != nullptr                                                        \
         ? (lambda_body)(reinterpret_cast<aclrtStream>(stream_ptr))                 \
         : ([&]() -> uint32_t {                                                     \
               static const std::string _xe_op_name(op_name_lit);                   \
               return xengine_ascend_status::dispatch_async_impl(                   \
                   _xe_op_name, (lambda_body));                                     \
           })())
