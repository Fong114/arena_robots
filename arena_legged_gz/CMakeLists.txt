cmake_minimum_required(VERSION 3.14)
project(arena_legged_gz)

find_package(ament_cmake REQUIRED)
find_package(gz-sim8 REQUIRED)
find_package(sdformat14 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_library(ArenaLeggedDrive SHARED
  src/LeggedDrive.cc
)
target_compile_features(ArenaLeggedDrive PUBLIC cxx_std_17)
target_include_directories(ArenaLeggedDrive PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ArenaLeggedDrive PUBLIC
  gz-sim8::gz-sim8
  sdformat14::sdformat14
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
)

install(TARGETS ArenaLeggedDrive
  LIBRARY DESTINATION lib
)
install(DIRECTORY include/
  DESTINATION include
)

ament_package()
