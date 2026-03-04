cmake_minimum_required(VERSION 3.15)
project(physengine_server CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(physengine_server src/main.cpp)

target_include_directories(physengine_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# Windows 下的 Release 优化，并强制使用 utf-8 编码读取源码
if (MSVC)
  target_compile_options(physengine_server PRIVATE /O2 /utf-8)
endif()