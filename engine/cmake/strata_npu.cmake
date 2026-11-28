# Both headers are public Intel/oneAPI driver ABIs. The runtime loads the system
# Level Zero loader on demand. No OpenVINO SDK or redistributable is required.
function(strata_add_npu root)
  find_path(STRATA_LEVEL_ZERO_INCLUDE ze_api.h PATH_SUFFIXES level_zero REQUIRED)
  find_path(STRATA_NPU_GRAPH_INCLUDE ze_graph_ext.h PATH_SUFFIXES level_zero REQUIRED)
  set(vendor "${root}/third_party/strata-llama/vendor")
  add_library(strata_dflash2_npu STATIC "${root}/src/draft/npu_dflash2.cpp" "${vendor}/hash/sha256/sha256.c")
  option(STRATA_NPU_BLOCK_CONTROL "Build the matched active/idle NPU benchmark fixture" OFF)
  if(STRATA_NPU_BLOCK_CONTROL)
    target_include_directories(strata_dflash2_npu PRIVATE "${root}/tests/core")
    target_compile_definitions(strata_dflash2_npu PRIVATE STRATA_NPU_BLOCK_CONTROL=1)
  endif()
  target_include_directories(strata_dflash2_npu PUBLIC "${root}/include" PRIVATE
    "${STRATA_LEVEL_ZERO_INCLUDE}" "${STRATA_NPU_GRAPH_INCLUDE}" "${vendor}" "${vendor}/hash")
  target_link_libraries(strata_dflash2_npu PRIVATE ${CMAKE_DL_LIBS})
  add_executable(strata-npu-replay "${root}/src/draft/npu_replay.cpp")
  target_link_libraries(strata-npu-replay PRIVATE strata_dflash2_npu)
endfunction()

