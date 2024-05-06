/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * ascendc_ops is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 * http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file io.h
 * \brief
 */

#pragma once

#include <string>

namespace ascendc::op::test::utils {

[[maybe_unused]] bool FileExist(const std::string &filePath);

[[maybe_unused]] bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize);

[[maybe_unused]] bool WriteFile(const std::string &filePath, const void *buffer, size_t size);

} // namespace ascendc::op::test::utils
