cmake_minimum_required(VERSION 3.22)
project(resident_primal LANGUAGES CUDA CXX)
add_library(resident_primal SHARED resident.cu)
set_target_properties(resident_primal PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
