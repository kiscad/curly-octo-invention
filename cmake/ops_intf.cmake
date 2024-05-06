# Copyright (c) 2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

add_library(intf_pub INTERFACE)

target_include_directories(intf_pub INTERFACE
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/extra_inc
)

target_link_directories(intf_pub INTERFACE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

target_compile_options(intf_pub INTERFACE
        -fPIC
        -O2
        -Wall
        $<$<CONFIG:Debug>:-g>
        $<IF:$<VERSION_GREATER:${CMAKE_C_COMPILER_VERSION},4.8.5>,-fstack-protector-strong,-fstack-protector-all>
)

target_compile_definitions(intf_pub INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=0>
        $<$<CONFIG:Release>:_FORTIFY_SOURCE=2>
        $<$<BOOL:${BUILD_OPEN_PROJECT}>:BUILD_OPEN_PROJECT>
)

target_link_options(intf_pub INTERFACE
        $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:-pie>
        $<$<CONFIG:Release>:-s>
        -Wl,-z,relro
        -Wl,-z,now
        -Wl,-z,noexecstack
)
