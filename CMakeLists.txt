# CMake build for LBFAST, an alternative to the Makefile (docs/CMAKE.md).
#
# Both build systems read the source lists and compiler flags from
# lbfast_build.mk. The compile-time macros come from defines.h, as with make,
# unless LBFAST_USE_DEFINES_H=OFF. Then every macro of the user block of
# defines.h becomes a cache variable whose default is its value there, and
# CMake writes the chosen values to lbfast_config.h in the build directory,
# leaving defines.h untouched. This allows several configurations to be
# built side by side, each in its own build directory.
#
#   cmake -S . -B build -DGPUCC=80          # macros from defines.h
#   cmake --build build -j 8
#
#   cmake --preset 2c_27high_d              # one of the compile.sh variants
#   cmake --build --preset 2c_27high_d -j 8

cmake_minimum_required(VERSION 3.20)

# An in-source build would replace the LBFAST Makefile with a generated one.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR
    "In-source builds would overwrite the LBFAST Makefile. Remove the "
    "CMakeCache.txt and CMakeFiles/ just created here and use a separate "
    "build directory, e.g.  cmake -S . -B build")
endif()

# Default to the NVIDIA HPC SDK compilers when neither the command line nor
# the environment (FC, CC) chooses others.
if(NOT DEFINED CMAKE_Fortran_COMPILER AND NOT DEFINED ENV{FC})
  set(CMAKE_Fortran_COMPILER nvfortran)
endif()
if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED ENV{CC})
  set(CMAKE_C_COMPILER nvc)
endif()

project(LBFAST VERSION 1.1.0 LANGUAGES C Fortran)

# nvfortran builds every backend; gfortran (GNU) only LBFAST_BACKEND=cuda_cpp or hip_cpp (checked below)
if(NOT CMAKE_Fortran_COMPILER_ID MATCHES "^(NVHPC|GNU)$")
  message(FATAL_ERROR "LBFAST needs nvfortran from the NVIDIA HPC SDK (or gfortran for "
    "LBFAST_BACKEND=cuda_cpp or hip_cpp); CMake found ${CMAKE_Fortran_COMPILER_ID} (${CMAKE_Fortran_COMPILER}). "
    "Select it with -DCMAKE_Fortran_COMPILER=nvfortran in a new build directory.")
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING
    "Release (flags of make nvfortran*) or Debug (make nvfortran*-debug)" FORCE)
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Release Debug)
if(NOT CMAKE_BUILD_TYPE MATCHES "^(Release|Debug)$")
  message(FATAL_ERROR "CMAKE_BUILD_TYPE must be Release or Debug, not '${CMAKE_BUILD_TYPE}'.")
endif()

set(GPUCC "all" CACHE STRING
  "GPU compute capability, passed as -gpu=cc<GPUCC> (e.g. 80, 90, all), as make GPUCC=...")
option(LBFAST_MPI "Build the MPI version (-DMPI), as make nvfortran-mpi" ON)
option(LBFAST_NVML "Enable NVML power monitoring (-D_NVML), as make nvfortran-nvml" OFF)
option(LBFAST_USE_DEFINES_H
  "Take the compile-time macros from defines.h, as make does; OFF takes them from cache variables" ON)
set(LBFAST_EXTRA_DEFINES "" CACHE STRING
  "Additional macros for every source, e.g. BOUNCE_BACK;GETPOWER or NAME=value")
set(LBFAST_EXE_NAME "main.x" CACHE STRING "Name of the executable")
set(LBFAST_BACKEND "cuda_fortran" CACHE STRING
  "GPU backend of the fused collide-and-stream kernel: cuda_fortran (default), cuda_cpp or hip_cpp (docs/CUDA_CPP_BACKEND.md)")
set_property(CACHE LBFAST_BACKEND PROPERTY STRINGS cuda_fortran cuda_cpp hip_cpp)
if(NOT LBFAST_BACKEND MATCHES "^(cuda_fortran|cuda_cpp|hip_cpp)$")
  message(FATAL_ERROR "LBFAST_BACKEND must be cuda_fortran (the default), cuda_cpp or hip_cpp, not '${LBFAST_BACKEND}'.")
endif()
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU" AND NOT LBFAST_BACKEND MATCHES "^(cuda_cpp|hip_cpp)$")
  message(FATAL_ERROR "gfortran builds only LBFAST_BACKEND=cuda_cpp or hip_cpp; the default backend needs "
    "nvfortran (OpenACC and CUDA Fortran). Add -DLBFAST_BACKEND=cuda_cpp, or select nvfortran in a "
    "new build directory.")
endif()
# hip_cpp: the sources of cuda_cpp compiled as HIP. Platform amd (the default): the CMake HIP language
# (CMake >= 3.21, CMAKE_HIP_COMPILER a clang of ROCm) for HIP_OFFLOAD_ARCH, linked with libamdhip64;
# platform nvidia (verification build): the CUDA language with the HIP headers of HIP_INCLUDE.
set(LBFAST_HIP_PLATFORM "amd" CACHE STRING "Platform of LBFAST_BACKEND=hip_cpp: amd (default) or nvidia")
set_property(CACHE LBFAST_HIP_PLATFORM PROPERTY STRINGS amd nvidia)
set(HIP_OFFLOAD_ARCH "gfx90a" CACHE STRING "AMD target of LBFAST_BACKEND=hip_cpp (gfx90a: MI250X)")
set(HIP_INCLUDE "" CACHE PATH "Headers of HIP for NVIDIA (hip/hip_runtime.h, hip/nvidia_detail/), LBFAST_HIP_PLATFORM=nvidia")
set(LBFAST_HIP_LINK_OPTIONS "" CACHE STRING "Extra link options of hip_cpp on AMD, e.g. an rpath to the HIP runtime")
set(LBFAST_CUDA_LANGUAGE OFF)
if(LBFAST_BACKEND STREQUAL "cuda_cpp")
  set(LBFAST_CUDA_LANGUAGE ON)
elseif(LBFAST_BACKEND STREQUAL "hip_cpp")
  if(NOT LBFAST_HIP_PLATFORM MATCHES "^(amd|nvidia)$")
    message(FATAL_ERROR "LBFAST_HIP_PLATFORM must be amd (the default) or nvidia, not '${LBFAST_HIP_PLATFORM}'.")
  endif()
  if(LBFAST_HIP_PLATFORM STREQUAL "nvidia")
    set(LBFAST_CUDA_LANGUAGE ON)
    if(NOT EXISTS "${HIP_INCLUDE}/hip/nvidia_detail/nvidia_hip_runtime.h")
      message(FATAL_ERROR "LBFAST_HIP_PLATFORM=nvidia needs HIP_INCLUDE, a directory holding hip/hip_runtime.h "
        "and hip/nvidia_detail/ (HIP for NVIDIA); HIP_INCLUDE='${HIP_INCLUDE}'.")
    endif()
  elseif(CMAKE_VERSION VERSION_LESS 3.21)
    message(FATAL_ERROR "LBFAST_BACKEND=hip_cpp on AMD needs CMake >= 3.21 (HIP language); this is ${CMAKE_VERSION}.")
  endif()
endif()
option(LBFAST_NVTX
  "NVTX ranges in the host functions of the C++ backend (LBFAST_BACKEND=cuda_cpp), for Nsight Systems, as make LBFAST_NVTX=1" OFF)
set(LBFAST_OUTPUT_DIR "" CACHE PATH "Directory of the executable (default: the build directory)")
# compile_commands.json, read by tests/check_build_systems.py and by editors.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Only the LBFAST flags below are used: drop the CMake defaults for each
# build type (e.g. -fast for Release), which the Makefile does not use.
foreach(lang IN ITEMS C Fortran)
  foreach(cfg IN ITEMS RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_${lang}_FLAGS_${cfg} "")
  endforeach()
endforeach()

# ---------------------------------------------------------------------------
# Source lists and flags shared with the Makefile
# ---------------------------------------------------------------------------
set(LBFAST_MK "${CMAKE_CURRENT_SOURCE_DIR}/lbfast_build.mk")
set(LBFAST_DEFINES_H "${CMAKE_CURRENT_SOURCE_DIR}/defines.h")
# Re-run CMake when either file changes (new sources, new flags, new macros).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${LBFAST_MK}" "${LBFAST_DEFINES_H}")

# Read the "NAME = value" assignments of lbfast_build.mk into CMake lists.
function(lbfast_read_mk file)
  file(READ "${file}" text)
  string(REGEX REPLACE "\\\\\n" " " text "${text}")
  string(REPLACE "\n" ";" lines "${text}")
  foreach(line IN LISTS lines)
    if(line MATCHES "^([A-Za-z0-9_]+)[ \t]*=(.*)$")
      set(name "${CMAKE_MATCH_1}")
      separate_arguments(value UNIX_COMMAND "${CMAKE_MATCH_2}")
      set(${name} "${value}" PARENT_SCOPE)
    endif()
  endforeach()
endfunction()

lbfast_read_mk("${LBFAST_MK}")
foreach(var IN ITEMS LBFAST_C_SOURCES LBFAST_NVML_C_SOURCES LBFAST_NVML_F_SOURCES
    LBFAST_F_SOURCES LBFAST_HEADERS LBFAST_FFLAGS LBFAST_ACCFLAGS LBFAST_CUDAFLAGS LBFAST_INFO
    LBFAST_LDFLAGS LBFAST_LINK_GPU_OPTS LBFAST_RELEASE_OPT LBFAST_RELEASE_LINK_OPT
    LBFAST_RELEASE_GPU_OPTS LBFAST_DEBUG_OPT LBFAST_DEBUG_LINK_OPT
    LBFAST_DEBUG_GPU_OPTS LBFAST_DEBUG_CHECKS LBFAST_CUDA_CPP_SOURCES
    LBFAST_CUDA_CPP_HEADERS LBFAST_NVCC_FLAGS LBFAST_NVCC_RELEASE_GPU_OPTS
    LBFAST_CXX_RUNTIME_LIBS LBFAST_NVCC_DEBUG_GPU_OPTS LBFAST_GNU_FFLAGS LBFAST_GNU_RELEASE_OPT LBFAST_GNU_DEBUG_OPT
    LBFAST_GNU_DEBUG_CHECKS LBFAST_GNU_CRAY_FFLAGS LBFAST_HIP_FLAGS LBFAST_HIP_RELEASE_GPU_OPTS LBFAST_HIP_DEBUG_GPU_OPTS LBFAST_HIP_LIBS
    LBFAST_HIP_NVIDIA_FLAGS)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "${var} is missing from lbfast_build.mk")
  endif()
endforeach()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(opt ${LBFAST_DEBUG_OPT})
  set(link_opt ${LBFAST_DEBUG_LINK_OPT})
  set(gpu_opts ${LBFAST_DEBUG_GPU_OPTS})
  set(checks ${LBFAST_DEBUG_CHECKS})
  set(nvcc_gpu_opts ${LBFAST_NVCC_DEBUG_GPU_OPTS})
  set(hip_gpu_opts ${LBFAST_HIP_DEBUG_GPU_OPTS})
else()
  set(opt ${LBFAST_RELEASE_OPT})
  set(link_opt ${LBFAST_RELEASE_LINK_OPT})
  set(gpu_opts ${LBFAST_RELEASE_GPU_OPTS})
  set(checks "")
  set(nvcc_gpu_opts ${LBFAST_NVCC_RELEASE_GPU_OPTS})
  set(hip_gpu_opts ${LBFAST_HIP_RELEASE_GPU_OPTS})
endif()
# gfortran: its own flags (lbfast_build.mk, LBFAST_GNU_*) for the Fortran sources and the link
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  set(fortran_common ${LBFAST_GNU_FFLAGS})
  # gfortran through the Cray wrapper ftn (Cray MPICH): LBFAST_GNU_CRAY_FFLAGS, as make ftn-mpi
  if(CMAKE_Fortran_COMPILER_WRAPPER STREQUAL "CrayPrgEnv")
    list(APPEND fortran_common ${LBFAST_GNU_CRAY_FFLAGS})
  endif()
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(fortran_opt ${LBFAST_GNU_DEBUG_OPT})
    set(fortran_checks ${LBFAST_GNU_DEBUG_CHECKS})
  else()
    set(fortran_opt ${LBFAST_GNU_RELEASE_OPT})
    set(fortran_checks "")
  endif()
  set(fortran_link_opt ${fortran_opt})
else()
  set(fortran_common ${LBFAST_FFLAGS})
  set(fortran_opt ${opt})
  set(fortran_checks ${checks})
  set(fortran_link_opt ${link_opt})
endif()

# C++ CUDA backend (LBFAST_BACKEND=cuda_cpp): its sources are compiled with
# nvcc, for the compute capability GPUCC, with the optimisation flags of the
# build type (opt, below) and the nvcc options of lbfast_build.mk, as make
# does. The executable is linked by the Fortran compiler with the static CUDA
# runtime of the toolkit of the CUDA compiler (CUDA::cudart_static, below);
# CMake must not add a second copy of it.
if(LBFAST_CUDA_LANGUAGE)
  if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    set(CMAKE_CUDA_COMPILER nvcc)
  endif()
  if(GPUCC STREQUAL "all")
    set(CMAKE_CUDA_ARCHITECTURES all)
  else()
    set(CMAKE_CUDA_ARCHITECTURES "${GPUCC}-real")
  endif()
  set(CMAKE_CUDA_RUNTIME_LIBRARY None)
  enable_language(CUDA)
  foreach(cfg IN ITEMS RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_CUDA_FLAGS_${cfg} "")
  endforeach()
  # The Fortran compiler links the executable with the CUDA runtime given explicitly, as make does
  # (-L<toolkit>/lib64 -lcudart_static -ldl -lrt -lpthread). The implicit link directories and
  # libraries that CMake detected for the CUDA compiler, those of the toolkit and of the host
  # compiler of nvcc, are not added: with gfortran and an nvcc whose host compiler is another gcc
  # (-ccbin), the directories of that gcc come first and give the linker an older libgfortran.
  foreach(kind IN ITEMS IMPLICIT HOST_IMPLICIT)
    set(CMAKE_CUDA_${kind}_LINK_DIRECTORIES "")
    set(CMAKE_CUDA_${kind}_LINK_LIBRARIES "")
  endforeach()
elseif(LBFAST_BACKEND STREQUAL "hip_cpp")
  # hip_cpp on AMD: the HIP language for HIP_OFFLOAD_ARCH, flags only from lbfast_build.mk; the Fortran
  # compiler links with libamdhip64 (below), without the implicit libraries of the HIP compiler
  set(CMAKE_HIP_ARCHITECTURES "${HIP_OFFLOAD_ARCH}")
  enable_language(HIP)
  foreach(cfg IN ITEMS RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_HIP_FLAGS_${cfg} "")
  endforeach()
  foreach(kind IN ITEMS IMPLICIT HOST_IMPLICIT)
    set(CMAKE_HIP_${kind}_LINK_DIRECTORIES "")
    set(CMAKE_HIP_${kind}_LINK_LIBRARIES "")
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Compile-time macros
# ---------------------------------------------------------------------------
# The user block of defines.h is the part between
# "#ifndef LBFAST_CMAKE_CONFIG" and "#else". Each "#define NAME" (ON),
# "#define noNAME" (OFF) or "#define NAME value" line defines one macro.
file(READ "${LBFAST_DEFINES_H}" defines_text)
string(REPLACE "\n" ";" defines_lines "${defines_text}")
set(block_lines "")
set(macro_names "")
set(in_block FALSE)
foreach(line IN LISTS defines_lines)
  if(line MATCHES "^#ifndef[ \t]+LBFAST_CMAKE_CONFIG")
    set(in_block TRUE)
    continue()
  endif()
  if(NOT in_block)
    continue()
  endif()
  if(line MATCHES "^#else")
    break()
  endif()
  list(APPEND block_lines "${line}")
  if(line MATCHES "^#define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(.*)$")
    set(name "${CMAKE_MATCH_1}")
    string(STRIP "${CMAKE_MATCH_2}" value)
    if(value STREQUAL "")
      if(name MATCHES "^no([A-Z_].*)$")
        set(name "${CMAKE_MATCH_1}")
        set(default_${name} OFF)
      else()
        set(default_${name} ON)
      endif()
      set(kind_${name} switch)
    else()
      set(default_${name} "${value}")
      set(kind_${name} value)
    endif()
    list(APPEND macro_names "${name}")
  endif()
endforeach()
if(NOT macro_names)
  message(FATAL_ERROR "No user block (#ifndef LBFAST_CMAKE_CONFIG ... #else) found in defines.h")
endif()

set(LBFAST_CONFIG_HEADER "${CMAKE_CURRENT_BINARY_DIR}/lbfast_config.h")
set(config_definitions "")
if(LBFAST_USE_DEFINES_H)
  # A macro given on the command line would be silently ignored: refuse it.
  set(ignored "")
  foreach(name IN LISTS macro_names)
    if(DEFINED CACHE{${name}})
      list(APPEND ignored "${name}")
    endif()
  endforeach()
  if(ignored)
    list(JOIN ignored ", " ignored)
    message(FATAL_ERROR "Macros set as cache variables (${ignored}) are ignored "
      "while LBFAST_USE_DEFINES_H=ON, which takes them from defines.h. Add "
      "-DLBFAST_USE_DEFINES_H=OFF, or use a new build directory to go back to defines.h.")
  endif()
else()
  # One cache variable per macro, defaulting to defines.h; the header keeps
  # the layout of the user block with the chosen values.
  set(config "/* Generated by CMake from the user block of defines.h and the cache\n"
             "   variables of this build directory: change those, not this file. */\n")
  foreach(line IN LISTS block_lines)
    if(line MATCHES "^#define[ \t]+(no)?([A-Za-z_][A-Za-z0-9_]*)")
      set(name "${CMAKE_MATCH_2}")
      if(NOT DEFINED kind_${name})
        set(name "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
      endif()
      if(kind_${name} STREQUAL "switch")
        option(${name} "defines.h macro ${name} (OFF writes #define no${name})" ${default_${name}})
        if(${name})
          set(line "#define ${name}")
        else()
          set(line "#define no${name}")
        endif()
      else()
        set(${name} "${default_${name}}" CACHE STRING "defines.h macro ${name}")
        if("${${name}}" STREQUAL "")
          message(FATAL_ERROR "Macro ${name} needs a value.")
        endif()
        set(line "#define ${name} ${${name}}")
      endif()
    endif()
    string(APPEND config "${line}\n")
  endforeach()
  file(CONFIGURE OUTPUT "${LBFAST_CONFIG_HEADER}" CONTENT "${config}" @ONLY)
  list(APPEND config_definitions LBFAST_CMAKE_CONFIG)
endif()
# The macro of the C++ backend, for the Fortran and CUDA sources only, as make gives it (the C
# helpers get none)
set(backend_definitions "")
if(LBFAST_BACKEND STREQUAL "cuda_cpp")
  set(backend_definitions LBFAST_CUDA_CPP)
elseif(LBFAST_BACKEND STREQUAL "hip_cpp")
  set(backend_definitions LBFAST_HIP_CPP)
  if(LBFAST_HIP_PLATFORM STREQUAL "nvidia")
    list(APPEND backend_definitions LBFAST_HIP_NVIDIA)
  endif()
endif()

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
set(c_sources ${LBFAST_C_SOURCES})
set(f_sources ${LBFAST_F_SOURCES})
if(LBFAST_BACKEND MATCHES "^(cuda_cpp|hip_cpp)$")
  # no CUDA Fortran source in the C++ build
  list(FILTER f_sources EXCLUDE REGEX "^lb_cuda_")
endif()
if(LBFAST_NVML)
  list(APPEND c_sources ${LBFAST_NVML_C_SOURCES})
  list(PREPEND f_sources ${LBFAST_NVML_F_SOURCES})
endif()

# Flags, as composed in the Makefile: every Fortran source gets the common
# flags, lb_cuda_*.f90 add LBFAST_CUDAFLAGS, the others add -DMPI. The default
# backend compiles and links with OpenACC and gives every Fortran source the
# GPU options; cuda_cpp builds no CUDA Fortran source and gives the Fortran
# sources no GPU option.
if(LBFAST_BACKEND MATCHES "^(cuda_cpp|hip_cpp)$")
  set(acc_flags "")
  set(fortran_flags ${fortran_opt} ${fortran_common} ${fortran_checks})
  set(cuda_fortran_flags ${opt} ${LBFAST_FFLAGS} "-gpu=cc${GPUCC},${gpu_opts}" ${LBFAST_INFO} ${checks})
else()
  set(acc_flags ${LBFAST_ACCFLAGS})
  set(fortran_flags ${opt} ${LBFAST_FFLAGS} ${acc_flags} "-gpu=cc${GPUCC},${gpu_opts}" ${LBFAST_INFO} ${checks})
  set(cuda_fortran_flags ${fortran_flags})
endif()
set(header_deps "")
foreach(header IN LISTS LBFAST_HEADERS)
  list(APPEND header_deps "${CMAKE_CURRENT_SOURCE_DIR}/${header}")
endforeach()
if(NOT LBFAST_USE_DEFINES_H)
  list(APPEND header_deps "${LBFAST_CONFIG_HEADER}")
endif()
if(LBFAST_MPI)
  find_package(MPI REQUIRED COMPONENTS Fortran)
  # the module mpi must come from an MPI library built with this Fortran compiler (its test
  # compilation of "use mpi" fails with the module of another compiler)
  if(NOT MPI_Fortran_HAVE_F90_MODULE)
    message(FATAL_ERROR "The MPI library found (${MPI_Fortran_COMPILER}) has no Fortran module mpi "
      "usable by ${CMAKE_Fortran_COMPILER}: use an MPI library built with this compiler.")
  endif()
  # The compile options of the MPI wrappers (for instance -fexceptions -pthread of an Open MPI built
  # with gcc, which mpif90 and mpicc both add; none with the MPI of the NVIDIA HPC SDK) reach the
  # Fortran sources and the C helpers, as with make, but not the CUDA sources, which make compiles
  # with nvcc and no wrapper: the executable links MPI::MPI_Fortran, which would pass them to nvcc.
  get_target_property(mpi_fortran_options MPI::MPI_Fortran INTERFACE_COMPILE_OPTIONS)
  if(mpi_fortran_options)
    list(TRANSFORM mpi_fortran_options REPLACE "^(.+)$" "$<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:\\1>")
    set_property(TARGET MPI::MPI_Fortran PROPERTY INTERFACE_COMPILE_OPTIONS "${mpi_fortran_options}")
  endif()
endif()

# Module dependencies. The CMake dependency scanner of the Makefile
# generators misses "use" statements whose continuation lines contain
# preprocessor directives, which LBFAST uses throughout, and ignores
# per-source macros such as -DMPI. Each Fortran source is therefore an
# object library, ordered by the module/use statements found below with a
# plain text search. The search ignores #ifdef, so it may add an unneeded
# ordering, never miss one. Sources that do not depend on each other compile
# in parallel, and an object is rebuilt when any source it depends on,
# directly or not, changes.
set(fortran_targets "")
foreach(src IN LISTS f_sources)
  get_filename_component(stem "${src}" NAME_WE)
  set(tgt "lbfast_${stem}")
  list(APPEND fortran_targets ${tgt})
  set(src_${tgt} "${src}")
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/${src}" lines
    REGEX "^[ \t]*([Mm][Oo][Dd][Uu][Ll][Ee]|[Uu][Ss][Ee])[ \t,:]")
  set(uses_${tgt} "")
  foreach(line IN LISTS lines)
    string(TOLOWER "${line}" line)
    if(line MATCHES "^[ \t]*module[ \t]+([a-z0-9_]+)[ \t]*(!.*)?$"
        AND NOT CMAKE_MATCH_1 STREQUAL "procedure")
      set(provider_${CMAKE_MATCH_1} "${tgt}")
    elseif(line MATCHES "^[ \t]*use[ \t]*(,[ \t]*non_intrinsic[ \t]*)?(::)?[ \t]*([a-z0-9_]+)")
      list(APPEND uses_${tgt} "${CMAKE_MATCH_3}")
    endif()
  endforeach()
endforeach()

set(index 0)
foreach(tgt IN LISTS fortran_targets)
  set(src "${src_${tgt}}")
  add_library(${tgt} OBJECT "${src}")
  set(deps "")
  foreach(module IN LISTS uses_${tgt})
    set(provider "${provider_${module}}")
    if(provider STREQUAL "" OR provider STREQUAL tgt)
      continue()   # intrinsic or external (mpi, openacc, cudafor, ...), or own module
    endif()
    list(FIND fortran_targets ${provider} provider_index)
    if(provider_index GREATER index)
      message(FATAL_ERROR "${src} uses module ${module}, defined in ${src_${provider}}, "
        "which comes after it in LBFAST_F_SOURCES (lbfast_build.mk). Fix the order: "
        "the Makefile compiles the sources in that order.")
    endif()
    add_dependencies(${tgt} ${provider})
    list(APPEND deps "${CMAKE_CURRENT_SOURCE_DIR}/${src_${provider}}" ${deps_${provider}})
  endforeach()
  list(REMOVE_DUPLICATES deps)
  set(deps_${tgt} ${deps})
  math(EXPR index "${index} + 1")

  set_target_properties(${tgt} PROPERTIES
    Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules")
  target_include_directories(${tgt} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
  if(src MATCHES "^lb_cuda_")
    target_compile_options(${tgt} PRIVATE ${cuda_fortran_flags})
  else()
    target_compile_options(${tgt} PRIVATE ${fortran_flags})
  endif()
  target_compile_definitions(${tgt} PRIVATE ${config_definitions} ${backend_definitions} ${LBFAST_EXTRA_DEFINES})
  if(src MATCHES "^lb_cuda_")
    target_compile_options(${tgt} PRIVATE ${LBFAST_CUDAFLAGS})
  elseif(LBFAST_MPI)
    target_compile_definitions(${tgt} PRIVATE MPI)
  endif()
  if(LBFAST_NVML)
    target_compile_definitions(${tgt} PRIVATE _NVML)
  endif()
  if(LBFAST_MPI)
    target_link_libraries(${tgt} PRIVATE MPI::MPI_Fortran)
  endif()
  set_property(SOURCE "${src}" APPEND PROPERTY OBJECT_DEPENDS ${header_deps} ${deps})
endforeach()

add_executable(lbfast ${c_sources})
target_link_libraries(lbfast PRIVATE ${fortran_targets})
if(LBFAST_BACKEND MATCHES "^(cuda_cpp|hip_cpp)$")
  target_sources(lbfast PRIVATE ${LBFAST_CUDA_CPP_SOURCES})
  set(cuda_header_deps ${header_deps})
  foreach(header IN LISTS LBFAST_CUDA_CPP_HEADERS)
    list(APPEND cuda_header_deps "${CMAKE_CURRENT_SOURCE_DIR}/${header}")
  endforeach()
  if(LBFAST_BACKEND STREQUAL "cuda_cpp")
    set(backend_compile_options ${LBFAST_NVCC_FLAGS} ${nvcc_gpu_opts})
  elseif(LBFAST_HIP_PLATFORM STREQUAL "nvidia")
    # -x cu of LBFAST_HIP_NVIDIA_FLAGS is the language CMake already gives the .cu sources
    set(hip_nv_flags ${LBFAST_HIP_NVIDIA_FLAGS})
    list(REMOVE_ITEM hip_nv_flags -x cu)
    set(backend_compile_options ${hip_nv_flags} "-I${HIP_INCLUDE}" ${LBFAST_NVCC_FLAGS} ${nvcc_gpu_opts})
  else()
    set_source_files_properties(${LBFAST_CUDA_CPP_SOURCES} PROPERTIES LANGUAGE HIP)
    set(backend_compile_options ${LBFAST_HIP_FLAGS} ${hip_gpu_opts})
  endif()
  set_source_files_properties(${LBFAST_CUDA_CPP_SOURCES} PROPERTIES
    COMPILE_OPTIONS "${backend_compile_options}"
    COMPILE_DEFINITIONS "${backend_definitions}"
    OBJECT_DEPENDS "${cuda_header_deps}")
  if(LBFAST_NVTX AND LBFAST_BACKEND STREQUAL "hip_cpp")
    message(FATAL_ERROR "LBFAST_NVTX is a CUDA option; it is not available with LBFAST_BACKEND=hip_cpp.")
  endif()
  if(LBFAST_NVTX)
    # header-only NVTX 3 of the CUDA toolkit, which needs libdl
    set_property(SOURCE ${LBFAST_CUDA_CPP_SOURCES} APPEND PROPERTY COMPILE_DEFINITIONS LBFAST_NVTX)
    target_link_libraries(lbfast PRIVATE ${CMAKE_DL_LIBS})
  endif()
endif()
set_target_properties(lbfast PROPERTIES
  OUTPUT_NAME "${LBFAST_EXE_NAME}"
  SUFFIX ""
  LINKER_LANGUAGE Fortran)
if(LBFAST_OUTPUT_DIR)
  set_target_properties(lbfast PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${LBFAST_OUTPUT_DIR}")
endif()
target_include_directories(lbfast PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(lbfast PRIVATE ${opt})
target_compile_definitions(lbfast PRIVATE ${config_definitions} ${LBFAST_EXTRA_DEFINES})
if(LBFAST_NVML)
  set_property(SOURCE ${LBFAST_NVML_C_SOURCES} APPEND PROPERTY COMPILE_DEFINITIONS _NVML)
  set_property(SOURCE ${LBFAST_NVML_C_SOURCES} APPEND PROPERTY OBJECT_DEPENDS ${header_deps})
endif()
if(LBFAST_BACKEND STREQUAL "hip_cpp" AND LBFAST_HIP_PLATFORM STREQUAL "amd")
  # linked by the Fortran compiler with the shared HIP runtime (libamdhip64 of ROCM_PATH or of the HIP
  # compiler's installation)
  get_filename_component(hip_compiler_dir "${CMAKE_HIP_COMPILER}" DIRECTORY)
  find_library(LBFAST_AMDHIP64 amdhip64 HINTS "$ENV{ROCM_PATH}/lib" "${hip_compiler_dir}/../lib"
    "${hip_compiler_dir}/../../lib" REQUIRED)
  target_link_options(lbfast PRIVATE ${fortran_link_opt} ${fortran_checks} ${LBFAST_HIP_LINK_OPTIONS})
  target_link_libraries(lbfast PRIVATE "${LBFAST_AMDHIP64}")
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_link_libraries(lbfast PRIVATE ${LBFAST_CXX_RUNTIME_LIBS})
  endif()
elseif(LBFAST_BACKEND MATCHES "^(cuda_cpp|hip_cpp)$")
  # linked by the Fortran compiler without -cuda, with the static CUDA runtime of the toolkit of
  # the CUDA compiler (CMAKE_CUDA_RUNTIME_LIBRARY is None, so this is the only copy)
  find_package(CUDAToolkit REQUIRED)
  target_link_options(lbfast PRIVATE ${fortran_link_opt} ${fortran_checks})
  target_link_libraries(lbfast PRIVATE CUDA::cudart_static)
  # debug builds: the C++ run time for the exception tables of the unoptimized backend objects
  # (LBFAST_CXX_RUNTIME_LIBS of lbfast_build.mk, as the debug targets of make)
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_link_libraries(lbfast PRIVATE ${LBFAST_CXX_RUNTIME_LIBS})
  endif()
else()
  target_link_options(lbfast PRIVATE
    ${link_opt} ${acc_flags} ${LBFAST_LDFLAGS} "-gpu=cc${GPUCC},${LBFAST_LINK_GPU_OPTS}" ${LBFAST_INFO} ${checks})
endif()
if(LBFAST_MPI)
  target_link_libraries(lbfast PRIVATE MPI::MPI_Fortran)
endif()

if(LBFAST_NVML)
  # As the Makefile: NVML_INC and NVML_LIB from the environment, then the
  # default CUDA toolkit of the HPC SDK of the compiler ($NVHPC_ROOT/cuda,
  # NVHPC_ROOT being set by the SDK module or derived from nvfortran), then
  # its other CUDA versions, newest first.
  get_filename_component(compiler_dir "${CMAKE_Fortran_COMPILER}" REALPATH)
  get_filename_component(compiler_dir "${compiler_dir}" DIRECTORY)
  set(nvml_hints "")
  foreach(root IN ITEMS "$ENV{NVHPC_ROOT}" "${compiler_dir}/../..")
    if(root)
      list(APPEND nvml_hints "${root}/cuda")
      file(GLOB cuda_dirs LIST_DIRECTORIES true "${root}/cuda/[0-9]*")
      list(SORT cuda_dirs COMPARE NATURAL ORDER DESCENDING)
      foreach(dir IN LISTS cuda_dirs)
        list(APPEND nvml_hints "${dir}/targets/x86_64-linux" "${dir}")
      endforeach()
    endif()
  endforeach()
  find_path(NVML_INCLUDE_DIR nvml.h
    HINTS "$ENV{NVML_INC}" ${nvml_hints} ENV CUDA_HOME PATH_SUFFIXES include
    NO_DEFAULT_PATH)
  find_library(NVML_LIBRARY nvidia-ml
    HINTS "$ENV{NVML_LIB}" ${nvml_hints} ENV CUDA_HOME
    PATH_SUFFIXES lib64/stubs lib/stubs lib64 lib
    NO_DEFAULT_PATH)
  if(NOT NVML_INCLUDE_DIR OR NOT NVML_LIBRARY)
    message(FATAL_ERROR "NVML not found: set NVML_INCLUDE_DIR (directory of nvml.h) "
      "and NVML_LIBRARY (libnvidia-ml), or configure with -DLBFAST_NVML=OFF.")
  endif()
  set_property(SOURCE ${LBFAST_NVML_C_SOURCES} APPEND PROPERTY INCLUDE_DIRECTORIES "${NVML_INCLUDE_DIR}")
  # Link as the Makefile does, -L<dir> -lnvidia-ml. With the full path CMake
  # would add the directory, usually CUDA's lib/stubs, to the RPATH, and the
  # executable would then load the stub libcuda.so of that directory instead
  # of the driver (cuInit error 34).
  get_filename_component(NVML_LIBRARY_DIR "${NVML_LIBRARY}" DIRECTORY)
  target_link_options(lbfast PRIVATE "-L${NVML_LIBRARY_DIR}")
  target_link_libraries(lbfast PRIVATE nvidia-ml)
endif()

install(TARGETS lbfast RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
if(LBFAST_USE_DEFINES_H)
  set(macro_source "defines.h")
else()
  set(macro_source "${LBFAST_CONFIG_HEADER}")
endif()
message(STATUS "LBFAST ${PROJECT_VERSION}: ${CMAKE_BUILD_TYPE}, GPUCC=${GPUCC}, "
  "MPI=${LBFAST_MPI}, NVML=${LBFAST_NVML}, backend ${LBFAST_BACKEND}, executable ${LBFAST_EXE_NAME}")
message(STATUS "LBFAST macros from ${macro_source}")
if(LBFAST_EXTRA_DEFINES)
  message(STATUS "LBFAST extra macros: ${LBFAST_EXTRA_DEFINES}")
endif()
