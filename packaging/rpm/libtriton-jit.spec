# Vendor flavor and the matching CMake backend policy. Override at build
# time for other backends, e.g.:
#   rpmbuild --define "vendor_flavor mthreads" --define "backend MUSA" ...
# The source already supports the MUSA (Moore Threads) and MACA (MetaX)
# backends; only the build environment (SDK + torch) differs per vendor.
%{!?vendor_flavor: %global vendor_flavor nvidia}
%{!?backend: %global backend CUDA}

# CUDA and PyTorch are supplied by the selected vendor environment, not the
# RPM database. Keep automatic requirements for distro libraries and Python.
%global __requires_exclude ^(libcuda[.]so[.]1[(][)]|libcudart[.]so[.][0-9]+[(](libcudart[.]so[.][0-9]+)?[)]|(libtorch(_cpu|_cuda|_python)?|libc10(_cuda)?)[.]so[(][)])[(]64bit[)]$

Name:           libtriton-jit-%{vendor_flavor}
Version:        0.1.0
Release:        4%{?dist}
Summary:        Triton JIT runtime library

License:        MIT
URL:            https://github.com/flagos-ai/libtriton_jit
Source0:        libtriton-jit-%{version}.tar.gz

# Minimal BuildRequires - CUDA, PyTorch, Triton are container-provided
BuildRequires:  cmake
%if 0%{?openEuler}
BuildRequires:  python3-ninja
%else
BuildRequires:  ninja-build
%endif
BuildRequires:  gcc-c++
BuildRequires:  fmt-devel >= 8.1.1
%if 0%{?openEuler}
BuildRequires:  nlohmann-json-devel >= 3.10.5
%else
BuildRequires:  json-devel >= 3.10.5
%endif
BuildRequires:  python3-devel
BuildRequires:  patchelf
# standalone_compile.py imports packaging in the runtime Python environment.
Requires:       python3-packaging

%description
libtriton_jit is a C++ library providing Triton JIT runtime functionality.
It enables just-in-time compilation of Triton kernels for GPU acceleration.

%package devel
Summary:        Development files for %{name}
Requires:       %{name}%{?_isa} = %{version}-%{release}
Requires:       fmt-devel >= 8.1.1

%description devel
Development files (headers and CMake configs) for libtriton_jit.

%prep
%autosetup -n libtriton-jit-%{version}

%build
# Ensure pip-installed packages (torch, triton, pybind11) are visible
PY3_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
export PYTHONPATH=$(python3 -c "import site; print(':'.join(site.getsitepackages()))"):/usr/local/lib/python${PY3_VER}/site-packages:/usr/local/lib64/python${PY3_VER}/site-packages
export PATH=/usr/local/bin:$PATH
# Find torch cmake path without importing torch (avoids cuDNN dependency at configure time)
TORCH_CMAKE_PATH=$(python3 -c "import importlib.util; s=importlib.util.find_spec('torch'); import os; print(os.path.join(os.path.dirname(s.origin), 'share', 'cmake'))")
# openEuler 24.03 has no cmake_build/cmake_install macros. Use an explicit
# build directory with the distro's configure flags and portable CMake steps.
%cmake -S . -B build-rpm \
    -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_LIBDIR:PATH=%{_libdir} \
    -DBACKEND=%{backend} \
    -DCMAKE_CUDA_FLAGS="-Xcompiler -fPIE" \
    -DTorch_ROOT="${TORCH_CMAKE_PATH}" \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    -DFETCHCONTENT_QUIET=OFF \
    -DTRITON_JIT_USE_EXTERNAL_JSON=ON \
    -DTRITON_JIT_USE_EXTERNAL_FMTLIB=ON \
    -DTRITON_JIT_USE_EXTERNAL_PYBIND11=ON \
    -DTRITON_JIT_BUILD_OPERATORS=OFF \
    -DBUILD_TESTING=OFF \
    -DTRITON_JIT_INSTALL=ON

cmake --build build-rpm -- %{?_smp_mflags}

%install
DESTDIR=%{buildroot} cmake --install build-rpm

# Fix RPATH
find %{buildroot}%{_libdir} -name "*.so*" -type f -exec patchelf --remove-rpath {} \; || true

%files
%license LICENSE
%doc README.md
%{_libdir}/libtriton_jit.so
%{_libdir}/libtriton_jit_torch_resolver.so
%{_datadir}/triton_jit/scripts/*.py

%files devel
%{_includedir}/triton_jit/
%{_libdir}/cmake/TritonJIT/

%changelog
* Thu Sep 24 2026 The FlagOS Contributors <contact@flagos.io> - 0.1.0-4
- Resolve the kernel script directory under the Debian multiarch layout (multi-level probe, TRITON_JIT_SCRIPT_DIR override)
- Multi-backend packaging (vendor-parameterised packaging files)
- Relax the nlohmann_json floor to 3.10.5

* Fri Aug 07 2026 The FlagOS Contributors <contact@flagos.io> - 0.1.0-3
- Keep automatic distro runtime dependencies while filtering vendor libraries
- Pin the validated Python 3.9, PyTorch 2.8, and Triton 3.4 build stack

* Wed Aug 05 2026 The FlagOS Contributors <contact@flagos.io> - 0.1.0-2
- Build against EPEL fmt-devel and json-devel instead of vendoring them
- Drop bundled fmt files and require fmt-devel from the devel package

* Sun Feb 08 2026 FlagTree Project <contact@flagos.io> - 0.1.0-1
- Initial RPM release
