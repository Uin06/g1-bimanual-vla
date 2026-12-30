cmake_minimum_required(VERSION 3.10)
project(g1_onboard_tools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

set(UNITREE_SDK2_DIR "/home/unitree/unitree_sdk2-main" CACHE PATH "Path to unitree_sdk2 source/prebuilt directory")

if(EXISTS "${UNITREE_SDK2_DIR}/include/unitree/robot/channel/channel_factory.hpp")
    message(STATUS "Using UNITREE_SDK2_DIR=${UNITREE_SDK2_DIR} (arch=${CMAKE_SYSTEM_PROCESSOR})")

    set(_SDK_LIB_DIR "${UNITREE_SDK2_DIR}/lib/${CMAKE_SYSTEM_PROCESSOR}")
    set(_TP_LIB_DIR "${UNITREE_SDK2_DIR}/thirdparty/lib/${CMAKE_SYSTEM_PROCESSOR}")

    find_library(UNITREE_SDK2_STATIC unitree_sdk2 PATHS "${_SDK_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    find_library(DDSC_LIB ddsc PATHS "${_TP_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    find_library(DDSCXX_LIB ddscxx PATHS "${_TP_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

    add_library(unitree_sdk2_local INTERFACE)
    target_include_directories(unitree_sdk2_local INTERFACE
        "${UNITREE_SDK2_DIR}/include"
        "${UNITREE_SDK2_DIR}/thirdparty/include"
        "${UNITREE_SDK2_DIR}/thirdparty/include/ddscxx"
    )
    target_link_libraries(unitree_sdk2_local INTERFACE
        "${UNITREE_SDK2_STATIC}"
        "${DDSCXX_LIB}"
        "${DDSC_LIB}"
        Threads::Threads
    )
    set(_SDK_TARGET unitree_sdk2_local)
    set(_SDK_RPATH "${_TP_LIB_DIR}")
else()
    message(STATUS "UNITREE_SDK2_DIR not found (${UNITREE_SDK2_DIR}); falling back to find_package(unitree_sdk2)")
    find_package(unitree_sdk2 REQUIRED)
    set(_SDK_TARGET unitree_sdk2)
    set(_SDK_RPATH "")
endif()

foreach(_tgt g1_readonly_check inspire_readonly_bridge inspire_rw_bridge g1_arm_bridge)
    add_executable(${_tgt} "${CMAKE_CURRENT_SOURCE_DIR}/${_tgt}.cpp")
    target_include_directories(${_tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${_tgt} PRIVATE ${_SDK_TARGET} Threads::Threads)
    target_compile_options(${_tgt} PRIVATE -Wall -Wextra)
    if(_SDK_RPATH)
        set_target_properties(${_tgt} PROPERTIES
            BUILD_RPATH "${_SDK_RPATH}"
            INSTALL_RPATH "${_SDK_RPATH}"
        )
    endif()
endforeach()
