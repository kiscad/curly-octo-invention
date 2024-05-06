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
 * \file log.h
 * \brief
 */

#pragma once

#include <cstdio>
#include <type_traits>
#include <toolchain/slog.h>

#define LOG_ERR(fmt, args...) fprintf(stdout, "%s:%d [ERROR] " fmt "\n", __FILE__, __LINE__, ##args)
#define LOG_DBG(fmt, args...)                                                                                          \
    do {                                                                                                               \
        if (CheckLogLevel(OP, DLOG_DEBUG) == 1) {                                                                      \
            fprintf(stdout, "%s:%d [DEBUG] " fmt "\n", __FILE__, __LINE__, ##args);                                    \
        }                                                                                                              \
    } while (0)

#define LOG_IF(COND, LOG_FUNC)                                                                                         \
    static_assert(std::is_same<bool, std::decay<decltype(COND)>::type>::value, "condition should be bool");            \
    do {                                                                                                               \
        if (__builtin_expect((COND), 0)) {                                                                             \
            LOG_FUNC;                                                                                                  \
        }                                                                                                              \
    } while (0)

#define LOG_IF_EXPR(COND, LOG_FUNC, EXPR)                                                                              \
    static_assert(std::is_same<bool, std::decay<decltype(COND)>::type>::value, "condition should be bool");            \
    do {                                                                                                               \
        if (__builtin_expect((COND), 0)) {                                                                             \
            LOG_FUNC;                                                                                                  \
            EXPR;                                                                                                      \
        }                                                                                                              \
    } while (0)

#define IF_EXPR(COND, EXPR)                                                                                            \
    static_assert(std::is_same<bool, std::decay<decltype(COND)>::type>::value, "condition should be bool");            \
    do {                                                                                                               \
        if (__builtin_expect((COND), 0)) {                                                                             \
            EXPR;                                                                                                      \
        }                                                                                                              \
    } while (0)
