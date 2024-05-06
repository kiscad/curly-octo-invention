/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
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
 * \file platform.h
 * \brief 提供平台相关接口的打桩及辅助功能.
 */

#pragma once

#include <cstdint>
#include <map>
#include <any>
#include <string>

namespace ascendc::op::test::utils {

class Platform {
public:
    enum class SocVersion {
        Ascend910B1,
        Ascend910B2,
        Ascend910B3,
    };
    class SocSpec {
    public:
        std::map<std::string, std::map<std::string, std::any>> spec;

        bool Get(const char *label, const char *key, std::any &value) const;
        bool Get(const char *label, const char *key, std::string &value) const;
        bool Get(const char *label, const char *key, uint32_t &value) const;
        bool Get(const char *label, const char *key, uint64_t &value) const;
    };
    SocSpec socSpec;

    static void SetGlobalPlatform(Platform *platform);
    static Platform *GetGlobalPlatform();

    bool InitArgsInfo(int argc, char **argv);
    const char *GetExeAbsPath();

    Platform &SetSocVersion(const SocVersion &socVersion);
    [[maybe_unused]] [[nodiscard]] uint32_t GetCoreNum() const;
    [[maybe_unused]] [[nodiscard]] int64_t GetBlockDim() const;

    [[maybe_unused]] static void *LoadSo(const char *absPath);
    [[maybe_unused]] static bool UnLoadSo(void *hdl);
    [[maybe_unused]] [[nodiscard]] static void *LoadSoSym(void *hdl, const char *name);

    [[maybe_unused]] bool LoadTilingSo(const char *relPath);
    [[maybe_unused]] bool UnLoadTilingSo();
    [[maybe_unused]] [[nodiscard]] void *LoadTilingSoSym(const char *name);

private:
    void *tilingSoHdl_ = nullptr;
    std::string exeAbsPath_;
};

} // namespace ascendc::op::test::utils
