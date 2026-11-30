#pragma once

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>

namespace deep_gemm {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>> jit(nullptr);

inline void set_jit_pdl_compiler_flag(
    const std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>>& runtime,
    const bool enable_pdl) {
    if (runtime == nullptr)
        return;
    constexpr const char* kGdcFlag = "-DCUTLASS_ENABLE_GDC_FOR_SM100=1";
    auto& flags = runtime->default_compiler_options.extra_nvcc_flags;
    flags.erase(std::remove(flags.begin(), flags.end(), std::string(kGdcFlag)), flags.end());
    if (enable_pdl)
        flags.emplace_back(kGdcFlag);
}

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto include_dir = library_root / "include";
    const auto config = deep_jit::Config(
        library_root,
        "DG",
        "cutlass-" + std::to_string(CUTLASS_VERSION),
        {include_dir},
        {"deep_gemm/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([config] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(config);
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--diag-suppress=39,161,174,177,186,940");
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
        const bool enable_pdl = runtime->env.get<bool>("JIT_ENABLE_PDL", true);
        runtime->default_launch_options.enable_pdl = enable_pdl;
        set_jit_pdl_compiler_flag(runtime, enable_pdl);
        return runtime;
    });
}

}  // namespace deep_gemm
