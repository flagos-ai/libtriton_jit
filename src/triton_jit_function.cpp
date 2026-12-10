// Copyright 2026 FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "triton_jit/triton_jit_function.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "c10/util/Logging.h"
#include "fmt/core.h"
#include "pybind11/embed.h"

namespace triton_jit {

namespace {

  void prepend_sys_path_once(pybind11::list& path, const std::string& dir) {
    if (dir.empty()) {
      return;
    }
    pybind11::str entry(dir);
    if (!path.contains(entry)) {
      path.insert(0, entry);
    }
  }

}  // namespace

void ensure_initialized() {
  static std::atomic<bool> initialized {false};
  if (initialized.load(std::memory_order_acquire)) {
    return;
  }
  namespace py = pybind11;
  // Enforce lock order init_mu -> GIL so a thread holding the GIL cannot
  // deadlock against another thread holding init_mu while waiting for the GIL.
  std::optional<py::gil_scoped_release> release_held_gil;
  if (Py_IsInitialized() && PyGILState_Check()) {
    release_held_gil.emplace();
  }
  static std::mutex init_mu;
  std::lock_guard<std::mutex> lock(init_mu);
  if (initialized.load(std::memory_order_relaxed)) {
    return;
  }
  c10::initLogging();
  const bool embedded_init = !Py_IsInitialized();
  if (embedded_init) {
    Py_InitializeEx(false);
  }
  {
    // Set Python os.environ directly via pybind11
    py::gil_scoped_acquire gil;
    py::module_::import("os").attr("environ")["TRITON_JIT_BACKEND"] = BACKEND_NAME;

    std::string backend_name(BACKEND_NAME);
    if (backend_name == "mtgpu") {
      try {
        py::module_::import("torch_musa");
      } catch (const py::error_already_set& e) {
        std::cerr << "Warning: Failed to import torch_musa: " << e.what() << std::endl;
      }
    } else if (backend_name == "GCU") {
      try {
        py::module_::import("torch_gcu");
      } catch (const py::error_already_set& e) {
        std::cerr << "Warning: Failed to import torch_gcu: " << e.what() << std::endl;
      }
    }
  }
  if (embedded_init) {
    // Release the initializing thread's GIL so subsequent py::gil_scoped_acquire
    // scopes from any C++ thread can acquire and release it normally.
    (void)PyEval_SaveThread();
  }
  initialized.store(true, std::memory_order_release);
}

template <BackendPolicy Backend>
TritonJITFunctionImpl<Backend>::TritonJITFunctionImpl(std::string_view path, std::string_view name)
    : file_path_(std::string(path)), function_name_(std::string(name)) {
  // Embed Python to extract static signature
  namespace py = pybind11;
  ensure_initialized();
  py::gil_scoped_acquire gil;

  std::filesystem::path script_dir = get_script_dir();
  py::module_ sys = py::module_::import("sys");
  py::list sys_path = sys.attr("path");
  prepend_sys_path_once(sys_path, script_dir.string());
  py::module_ mod = py::module_::import("gen_ssig");
  py::object fn = mod.attr("extract_static_signature");
  py::object ans = fn(this->file_path_, this->function_name_);
  py::list arg_types_raw = ans.cast<py::list>();

  int num_args = arg_types_raw.size();
  std::vector<ArgType> arg_types;
  arg_types.reserve(num_args);
  for (auto item : arg_types_raw) {
    try {
      arg_types.push_back(ArgType(item.cast<int>()));
    } catch (const py::cast_error& e) {
      std::cerr << "Type error: " << e.what() << std::endl;
    }
  }
  this->static_sig_ = StaticSignature {num_args, arg_types};
}

template <BackendPolicy Backend>
const TritonKernelImpl<Backend>& TritonJITFunctionImpl<Backend>::get_kernel(std::string_view _signature,
                                                                            const CompileOptions& opts,
                                                                            int device_index,
                                                                            void* stream) const {
  std::string signature(_signature);
  // The cache key must encode everything that changes the compiled artifact. The old
  // key was just "{signature};{device_index}", so two launches that differed only in
  // num_warps/num_stages/opt_level collided on the same cache entry and the second
  // silently reused the first one's binary. Fold those compile options into the key.
  std::string key = detail::make_kernel_cache_key(signature, device_index, opts);

  {
    std::lock_guard<std::mutex> lock(overloads_mu_);
    auto pos = this->overloads_.find(key);
    if (pos != this->overloads_.end()) return pos->second;
  }
  {
    // Fail fast instead of compiling (and entering Python) while frozen or
    // while the launch stream is being captured into a graph.
    detail::refuse_if_frozen(stream,
                             fmt::format("{}:{} [{}]", this->file_path_, this->function_name_, signature));
    if (std::getenv("LTJ_DUMP_KEY")) {
      fmt::print(stderr, "[LTJ_CACHE_MISS] key={}\n", key);
    }
    // Compile kernel via Python
    namespace py = pybind11;
    ensure_initialized();
    py::gil_scoped_acquire gil;

    std::filesystem::path script_dir = get_script_dir();
    py::module_ sys = py::module_::import("sys");
    py::list sys_path = sys.attr("path");
    prepend_sys_path_once(sys_path, script_dir.string());
    py::module_ mod = py::module_::import("standalone_compile");
    py::object fn = mod.attr("compile_a_kernel");
    py::object ans;
    try {
      py::dict extra_dict;
      for (const auto& kv : opts.extra) {
        extra_dict[py::str(kv.first)] = py::str(kv.second);
      }
      ans = fn(this->file_path_,
               this->function_name_,
               signature,
               opts.num_warps,
               opts.num_stages,
               device_index,
               extra_dict);
    } catch (const py::error_already_set& e) {
      std::cerr << "Python exception: " << e.what() << std::endl;
      throw;
    }

    std::string cache_dir = ans.cast<std::string>();
    TritonKernelImpl<Backend> k(cache_dir, this->function_name_);

    std::lock_guard<std::mutex> lock(overloads_mu_);
    auto result = this->overloads_.try_emplace(std::move(key), std::move(k));
    return result.first->second;
  }
}

}  // namespace triton_jit

#ifdef BACKEND_NPU
#include "triton_jit/backends/npu_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::NpuBackend>;
#endif

#ifdef BACKEND_CUDA
#include "triton_jit/backends/cuda_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::CudaBackend>;
#endif

#ifdef BACKEND_IX
#include "triton_jit/backends/ix_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::IxBackend>;
#endif

#ifdef BACKEND_MUSA
#include "triton_jit/backends/musa_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::MusaBackend>;
#endif

#ifdef BACKEND_MACA
#include "triton_jit/backends/maca_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::MacaBackend>;
#endif

#ifdef BACKEND_GCU
#include "triton_jit/backends/gcu_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::GcuBackend>;

namespace {
struct GcuLibAutoInit {
  GcuLibAutoInit() {
    triton_jit::ensure_initialized();
  }
};
static GcuLibAutoInit gcu_lib_auto_init_;
}  // namespace
#endif

#ifdef BACKEND_HCU
#include "triton_jit/backends/hcu_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::HcuBackend>;
#endif

#ifdef BACKEND_MLU
#include "triton_jit/backends/mlu_backend.h"
template class triton_jit::TritonJITFunctionImpl<triton_jit::MluBackend>;
#endif
