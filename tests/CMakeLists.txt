include(${PROJECT_SOURCE_DIR}/cmake/deps.cmake)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
  ${kvpager_download_dir})
FetchContent_MakeAvailable(googletest)

file(GLOB test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
add_executable(kvpager_tests ${test_sources})
target_link_libraries(kvpager_tests PRIVATE kvpager GTest::gtest_main)
target_include_directories(kvpager_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_options(kvpager_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
if(KVPAGER_CUDA)
  target_sources(kvpager_tests PRIVATE cuda_kernels_test.cu)
endif()

if(KVPAGER_SANITIZE)
  # ASan can loop on DEADLYSIGNAL when ASLR is on
  add_test(NAME kvpager_tests COMMAND setarch ${CMAKE_SYSTEM_PROCESSOR} -R $<TARGET_FILE:kvpager_tests>)
  set_tests_properties(kvpager_tests PROPERTIES TIMEOUT 600)
else()
  include(GoogleTest)
  gtest_discover_tests(kvpager_tests NO_PRETTY_VALUES DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 300)
endif()
