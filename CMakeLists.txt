cmake_minimum_required(VERSION 3.16)
project(rmp_camera LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(nvblox_ros REQUIRED)
find_package(glog REQUIRED)
find_package(gflags REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(nvblox_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LinkDistance.msg"
  "srv/QueryIntegratedEsdf.srv"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces)

add_library(integrated_esdf_nvblox_component SHARED src/integrated_esdf_nvblox_node.cpp)
target_include_directories(integrated_esdf_nvblox_component PRIVATE include)
target_link_libraries(integrated_esdf_nvblox_component nvblox_ros::nvblox_ros_lib)
# nvblox exports a bare -lglog in addition to its imported target. Make the
# discovered location available when development dependencies use a local prefix.
target_link_libraries(integrated_esdf_nvblox_component glog::glog)
target_link_directories(integrated_esdf_nvblox_component PRIVATE "$<TARGET_FILE_DIR:glog::glog>")
# glog's dependencies also need this directory when it is installed outside the
# system loader paths (RUNPATH alone does not cover indirect dependencies).
set(RMP_QUERY_RUNTIME_DIRS "")
get_target_property(RMP_QUERY_GLOG_LIBRARY glog::glog IMPORTED_LOCATION_RELEASE)
if(NOT RMP_QUERY_GLOG_LIBRARY)
  get_target_property(RMP_QUERY_GLOG_LIBRARY glog::glog IMPORTED_LOCATION)
endif()
if(RMP_QUERY_GLOG_LIBRARY)
  get_filename_component(RMP_QUERY_LIBRARY_DIR "${RMP_QUERY_GLOG_LIBRARY}" DIRECTORY)
  list(APPEND RMP_QUERY_RUNTIME_DIRS "${RMP_QUERY_LIBRARY_DIR}")
endif()
# Some installed Isaac ROS GXF libraries use CUDA 12 while the source nvblox
# library was built with CUDA 11.7. NVIDIA's Python runtime package supplies
# the compatible CUDA 12 runtime on this workstation.
file(GLOB RMP_QUERY_CUDART12
  "$ENV{HOME}/.local/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12")
if(RMP_QUERY_CUDART12)
  list(GET RMP_QUERY_CUDART12 0 RMP_QUERY_CUDART12_LIBRARY)
  get_filename_component(RMP_QUERY_CUDART12_DIR "${RMP_QUERY_CUDART12_LIBRARY}" DIRECTORY)
  list(APPEND RMP_QUERY_RUNTIME_DIRS "${RMP_QUERY_CUDART12_DIR}")
endif()
if(RMP_QUERY_RUNTIME_DIRS)
  list(JOIN RMP_QUERY_RUNTIME_DIRS ":" RMP_QUERY_RUNTIME_PATH)
  configure_file(cmake/query_dependencies.dsv.in
    "${CMAKE_CURRENT_BINARY_DIR}/query_dependencies.dsv" @ONLY)
  ament_environment_hooks("${CMAKE_CURRENT_BINARY_DIR}/query_dependencies.dsv")
endif()
ament_target_dependencies(integrated_esdf_nvblox_component rclcpp rclcpp_components nvblox_msgs)
rosidl_get_typesupport_target(query_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
target_link_libraries(integrated_esdf_nvblox_component "${query_typesupport}")
rclcpp_components_register_nodes(integrated_esdf_nvblox_component
  "rmp_camera::IntegratedEsdfNvbloxNode")
set_target_properties(integrated_esdf_nvblox_component PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS integrated_esdf_nvblox_component LIBRARY DESTINATION lib)

# rosidl installs rmp_camera.srv and the package __init__. Install application
# modules into that package without a second ament_python_install_package target.
ament_get_python_install_dir(PYTHON_INSTALL_DIR)
file(GLOB APPLICATION_MODULES CONFIGURE_DEPENDS "rmp_camera/*.py")
list(FILTER APPLICATION_MODULES EXCLUDE REGEX "/__init__\\.py$")
install(FILES ${APPLICATION_MODULES} DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")

# Keep every executable already listed in setup.py, including local user additions.
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/list_python_entrypoints.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/setup.py"
  OUTPUT_VARIABLE ENTRYPOINTS OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" ENTRYPOINTS "${ENTRYPOINTS}")
foreach(ENTRY IN LISTS ENTRYPOINTS)
  string(REPLACE "=" ";" ENTRY_PARTS "${ENTRY}")
  list(GET ENTRY_PARTS 0 ENTRY_NAME)
  list(GET ENTRY_PARTS 1 ENTRY_CALLABLE)
  string(REPLACE ":" ";" CALLABLE_PARTS "${ENTRY_CALLABLE}")
  list(GET CALLABLE_PARTS 0 ENTRY_MODULE)
  list(GET CALLABLE_PARTS 1 ENTRY_FUNCTION)
  configure_file(cmake/python_entrypoint.in "executables/${ENTRY_NAME}" @ONLY)
  install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/executables/${ENTRY_NAME}"
    DESTINATION "lib/${PROJECT_NAME}")
endforeach()
install(DIRECTORY launch config urdf DESTINATION "share/${PROJECT_NAME}"
  PATTERN "__pycache__" EXCLUDE)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
