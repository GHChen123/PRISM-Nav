cmake_minimum_required(VERSION 3.16)
project(prism_nav LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(mavros_msgs REQUIRED)

find_package(CUDAToolkit QUIET)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS /usr/include /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu
)
find_library(NVINFER_LIB nvinfer
  HINTS /usr/lib /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu
)

if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND NVINFER_LIB)
  message(STATUS "Building prism_trt_node with ${NVINFER_LIB}")
  add_executable(prism_trt_node src/prism_trt_node.cpp)
  target_include_directories(prism_trt_node PRIVATE ${TENSORRT_INCLUDE_DIR})
  ament_target_dependencies(prism_trt_node
    rclcpp
    sensor_msgs
    geometry_msgs
    std_msgs
    mavros_msgs
  )
  target_link_libraries(prism_trt_node
    ${NVINFER_LIB}
    CUDA::cudart
  )
  install(TARGETS prism_trt_node
    DESTINATION lib/${PROJECT_NAME}
  )
else()
  message(WARNING "CUDA/TensorRT headers not found; skipping prism_trt_node C++ build.")
endif()

install(DIRECTORY config launch tensorrt
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
