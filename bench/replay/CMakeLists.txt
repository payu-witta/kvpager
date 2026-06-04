add_executable(kvreplay replay.cpp)
target_link_libraries(kvreplay PRIVATE kvpager::kvpager)
target_compile_options(kvreplay PRIVATE -Wall -Wextra -Wpedantic)
