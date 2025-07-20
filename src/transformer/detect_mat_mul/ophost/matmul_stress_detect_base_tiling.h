/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file matmul_stress_detect_base_tiling.h
 * \brief
 */
#ifndef __OP_HOST_MATMUL_STRESS_DETECT_BASE_TILING_H__
#define __OP_HOST_MATMUL_STRESS_DETECT_BASE_TILING_H__

#include "matmul_stress_detect_tiling.h"
#include "matmul_stress_detect_common.h"
#include "matmul_stress_detect_compile_info.h"
#include "tiling/tiling_base.h"

namespace optiling {
struct Tiling;
namespace matmul_stress_detect {
class MatmulV3BaseTiling : public TilingBaseClass {
public:
 public:
    explicit MatmulV3BaseTiling(gert::TilingContext* context)
        : TilingBaseClass(context), tilingData_(tilingDataSelf_) {
    }
    MatmulV3BaseTiling(gert::TilingContext* context,
                       DetectMatmulTilingData* tilingData,
                       TilingCalcSelect tilingSelect = TilingCalcSelect::BASE)
        : TilingBaseClass(context), tilingData_(*tilingData) {
        InitCompileInfo();
        tilingSelect_ = tilingSelect;
    }
    ~MatmulV3BaseTiling() override {
    }

protected:
    bool IsCapable() override { return true; };
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

    void InitCompileInfo();
protected:
    ge::graphStatus CheckAgrs();
    ge::graphStatus GetAgrs();
    virtual ge::graphStatus GetMoreAgrs();
    ge::graphStatus CheckDimsAligned310P();
    ge::graphStatus InitTilingData();
    void SetRunInfo();
    void SetNd2NzInfo();
    void SetParamsV310();
    void DoTilingKey();
    void DoBasicTiling();
    void FormulaicBaseBlockTiling();
    void CalL1TilingV200();
    void CalL1Tiling();
    void UpdateL1TilingStepK(uint64_t& stepK);
    bool DoL2CacheTiling();
    bool DoL2CacheTiling310P();
    virtual void UpdateNd2nzFlag() {};
    void DoNd2NzVectorTiling();
    void CalcNd2NzTiling(uint64_t dtypeSize, uint64_t nValue, uint64_t dValue, uint64_t& baseN, uint64_t& baseD);
    bool CheckUbOverFlow(uint64_t nAligned16, uint64_t nValue, const uint64_t& baseN,
                         const uint64_t& baseD, uint64_t dtypeSize);
    bool CheckBTSize(uint64_t baseN);
    template<CalcType T>
    void CalcBase(const std::vector<std::vector<uint64_t>>& baseMNK);
    void BalanceBaseBlockTiling();
    void CalBaseMBaseN(uint64_t& baseM, uint64_t& baseN,
                       uint64_t maxBaseM = BASIC_BLOCK_SIZE_128, uint64_t maxBaseN = BASIC_BLOCK_SIZE_256);
    void SetBaseBlockTiling();
    bool IsSupportSingleCoreSplitK() const;
    bool DoSingleCoreSplitKTiling();
    bool DoBL1FullLoadTiling();
    bool SupportMultiSplitK() const;
    bool DoDeterministicMultiCoreSplitKTiling();
    void CalTileFactor(uint64_t& nTile);
    void SetBasicBlockOf33();
    bool NeedSolveFixBound(bool nd2nzAUsingVnchwConv);
    bool CheckAoeTilingEnable(uint32_t aoeTilingEnable, const std::string &opName);
    void SetBasicBlockOf24(uint64_t &mTile, uint64_t &nTile, uint64_t &nL2TileLength, bool &is24Tiling);
    bool IsMixNd2nz();
    void InitL2SplitParams(DetectMatmulV3L2SplitParams &l2SplitParams) const;
    bool IsTailSmall(DetectMatmulV3L2SplitParams &l2SplitParams, uint64_t outL2Split, uint64_t innerL2Split,
                     uint64_t innerMaxConflict) const;
    bool CalcTile(uint64_t &outTile, uint64_t &innerTile, uint64_t &outL2Split, uint64_t &innerL2Split,
                  const bool isInnerBad) const;
    uint64_t GetTotalSize(uint64_t m, uint64_t k, uint64_t n, uint64_t aDtype, uint64_t bDtype) const;
    void DoIncreTiling();
    void GetV2Tiling();
    bool CheckMMTilingDataIsVaild();
    void FormulateBasicBlockDavid();
    void CalcTailBasicBlock();
    void IsSpecialScene(bool &nd2nzOnTheFlyA, bool &nd2nzOnTheFlyB);
private:
    DetectMatmulTilingData tilingDataSelf_;
protected:
    DetectMatmulV3CompileInfo compileInfo_;
    DetectMatmulV3Args args_;
    matmul_tiling::MultiCoreMatmulTiling mm_;
    DetectMatmulTilingData &tilingData_;
    DetectMatmulV3RunInfo runInfo_;
    uint64_t aDtypeSize_{1};
    uint64_t bDtypeSize_{1};
    uint64_t cDtypeSize_{1};
    MatmulV3Trans trans_ = MatmulV3Trans::NO_TRANS;
    TilingEnable tilingEnable_;
    bool m256Align_{false};
    bool kA256Align_{false};
    bool kB256Align_{false};
    bool n256Align_{false};
    std::vector<std::vector<uint64_t>> calcMBasic_;
    std::vector<std::vector<uint64_t>> calcMNBasic_;
    uint64_t l2TileLength_{0};
    uint64_t basicBlockBaseM_{BASIC_BLOCK_SIZE_256};
    uint32_t l2CacheFlag_{0};
    bool compileInfoInit_{false};
    TilingCalcSelect tilingSelect_ = TilingCalcSelect::ALL;
};
}
}
#endif // __OP_HOST_MATMUL_STRESS_DETECT_BASE_TILING_H__
