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
 * \file matmul_stress_detect_common.h
 * \brief
 */
#ifndef __OP_HOST_MATMUL_STRESS_DETECT_COMMON_H__
#define __OP_HOST_MATMUL_STRESS_DETECT_COMMON_H__

namespace ops {
/**
 * if y is 0, return x
 */
template <typename T>
typename std::enable_if <std::is_signed<T>::value, T>::type CeilDiv(T x, T y) {
  if (y != 0 && x != 0) {
    const T quotient = x / y;
    return (x % y != 0 && ((x ^ y) >= 0)) ? (quotient + 1) : quotient;
  }

  return x;
}

/**
 * if y is 0, return x
 */
template <typename T>
typename std::enable_if <std::is_unsigned<T>::value, T>::type CeilDiv(T x, T y) {
  if (y != 0 && x != 0) {
    const T quotient = x / y;
    return (x % y != 0) ? (quotient + 1) : quotient;
  }

  return x;
}


/**
 * if y is 0, return x
 */
template <typename T>
typename std::enable_if <std::is_integral<T>::value, T>::type FloorDiv(T x, T y) {
  return y == 0 ? x : x / y;
}

/**
 * if align is 0, return 0
 */
template <typename T>
typename std::enable_if <std::is_integral<T>::value, T>::type CeilAlign(T x, T align) {
  return CeilDiv(x, align) * align;
}

/**
 * if align is 0, return 0
 */
template <typename T>
typename std::enable_if <std::is_integral<T>::value, T>::type FloorAlign(T x, T align) {
  return align == 0 ? 0 : x / align * align;
}

template <typename T>
inline T CeilDivision(T num1, T num2) {
return CeilDiv(num1, num2);
}

inline int64_t CeilDivision(int64_t num1, int32_t num2) {
return CeilDiv(num1, static_cast<int64_t>(num2));
}
}  // namespace ops

namespace optiling {
namespace matmul_stress_detect {

constexpr uint64_t BASIC_ALIGN_16 = 16;
constexpr uint64_t BASIC_ALIGN_256 = 256;
constexpr uint64_t BASIC_ALIGN_512 = 512;
constexpr uint64_t MB_SIZE = 1024 * 1024;
constexpr uint64_t KB_SIZE = 1024;
constexpr uint64_t DB_SIZE = 2;
constexpr uint64_t DB_OFF_SIZE = 1;
constexpr uint64_t LOC_DATA_SIZE = 4;
constexpr uint64_t L2_TILE_LENGTH = 3072;
constexpr uint64_t L2_TILE_LENGTH_L2_128 = 1536;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint64_t BASIC_BLOCK_SIZE_64 = 64;
constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128;
constexpr uint64_t BIAS_TABLE_NUM = 256;
constexpr uint64_t BASIC_ALIGN_BLK = 256;
constexpr uint64_t DATA_SIZE_FP32 = 4;
constexpr uint64_t DATA_SIZE_FP16 = 2;
constexpr uint64_t L0C_SIZE_256_KB = 262144;
constexpr uint64_t NUM_HALF = 2;
constexpr uint64_t BASE_STEP = 1;
constexpr uint64_t ITER_COL_FIRST = 0;
constexpr uint64_t ITER_ROW_FIRST = 1;
constexpr uint64_t N_FIRST_COEFF = 10;
constexpr uint64_t SMALL_SHAPE_THRES = 256;
constexpr uint64_t IF_MULTIK_THRES = 8;
constexpr uint64_t FP16_BF16_DTYPE_SIZE = 2;
constexpr uint64_t FP32_HF32_DTYPE_SIZE = 4;
constexpr uint64_t SPLIT_K_THRES = 27392;
constexpr uint64_t ND2NZ_ON_THE_FLY_LIMIT = 65535;
constexpr uint64_t DETER_THRES_OUT_SIZE = 4;
constexpr uint64_t ALIGN_128 = 128;
constexpr uint64_t ALIGN_OUTER = 32;
constexpr uint64_t ALIGN_INNER = 256;
constexpr uint64_t RPC_WORKSIZE = 20;
constexpr size_t BIAS_IDX = 2;

enum class CalcType {
  M_BY_BASE_NK,
  MN_BY_BASE_K
};

enum class MatmulV3Trans
{
    NO_TRANS = 0,
    A_TRANS = 1,
    B_TRANS = 2,
    AB_TRANS = 3
};

enum class TilingCalcSelect  //选择不同的计算Tiling的方法
{
    ALL = 0,
    BASE = 1,
    SINGLE_CORE_SPLIT_K = 2,
    DETERMINISTIC_SPLIT_K = 3
};

enum class TilingEnableSplitCore // 互斥flag, 对应不同切K模板选择
{
    BASE = 0,
    SINGLE_CORE_SPLIT_K = 2,
    DETERMINISTIC_SPLIT_K = 3,
    MAX = 10 //模板类别不能超过10个
};

enum class TilingEnableFullLoad// 互斥flag, 对应不同全载模板选择
{
    BASE = 0,
    AL1_FULL_LOAD = 1,
    BL1_FULL_LOAD = 2,
    MAX = 10 //模板类别不能超过10个
};

enum class TilingEnableFixOpti// 互斥flag, 对应不同输出优化模板选择
{
    BASE = 0,
    BASE_ENABLE_ALIGNOUT = 1,
    MAX = 10 //模板类别不能超过10个
};

struct TilingEnable
{
    TilingEnableSplitCore tilingEnableSplitCore = TilingEnableSplitCore::BASE; //aoetilingenable的个位
    TilingEnableFullLoad tilingEnableFullLoad = TilingEnableFullLoad::BASE; //aoetilingenable的十位
    TilingEnableFixOpti tilingEnableFixOpti = TilingEnableFixOpti::BASE; //aoetilingenable的千位
};

struct DetectMatmulV3Args
{
    const char *opName = nullptr;
    bool isATrans = false;
    bool isBTrans = false;
    bool isHf32 = false;
    bool hasBias = false;
    bool nd2nzA = false;
    bool nd2nzB = false;
    ge::DataType aType = ge::DT_FLOAT16;
    ge::DataType bType = ge::DT_FLOAT16;
    ge::DataType cType = ge::DT_FLOAT16;
    ge::DataType biasType = ge::DT_FLOAT16;
    ge::Format aFormat = ge::FORMAT_ND;
    ge::Format bFormat = ge::FORMAT_ND;
    ge::Format outFormat = ge::FORMAT_ND;
    uint64_t mValue = 0L;
    uint64_t mOriValue = 0L;
    uint64_t nOriValue = 0L;
    uint64_t kValue = 0L;
    uint64_t nValue = 0L;
    double l2Ratio = 0;
};

struct DetectMatmulV3L2RunInfo
{
    uint64_t mTile = 1;
    uint64_t nTile = 1;
    uint64_t mTileBlock = 0;
    uint64_t nTileBlock = 0;
    uint64_t calOrder = 0;
};

struct DetectMatmulV3RunInfo
{
    bool needUpdate = false;
    uint64_t usedCoreNum = 1;
    uint64_t singleCoreM = 1;
    uint64_t singleCoreN = 1;
    uint64_t singleCoreK = 1;
    uint64_t baseM = 1;
    uint64_t baseN = 1;
    uint64_t baseK = 1;
    uint64_t stepKa = 1;
    uint64_t stepKb = 1;
    uint64_t depthA1 = 1;
    uint64_t depthB1 = 1;
    uint64_t stepM = 1;
    uint64_t stepN = 1;
    uint64_t iterateOrder = 0;
    uint64_t dbL0c = 0;
    uint64_t baseAN = 0;
    uint64_t baseAD = 0;
    uint64_t baseBN = 0;
    uint64_t baseBD = 0;
    DetectMatmulV3L2RunInfo l2Info;
};

struct DetectMatmulV3L2SplitParams
{
    uint64_t outBase = 0;
    uint64_t innerBase = 0;
    uint64_t outValue = 0;
    uint64_t innerValue = 0;
    uint64_t outDtypeSize = 0;
    uint64_t innerDtypeSize = 0;
    uint64_t maxConflictDim = 0;
    uint64_t minConflictDim = 0;
    uint64_t outTailCnt = 0;
    uint64_t innerTailCnt = 0;
};

const static std::map<ge::DataType, matmul_tiling::DataType> DTYPE_MAP =
{
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
};

template<typename T>
inline bool Is256BAlign(T base, uint64_t dTypeSize) {
    if (base * dTypeSize % 256 == 0) { // 256: align byte size
        return true;
    }
    return false;
};

template<typename T>
inline bool CheckNumberIsVaild(const T &number, const std::string &opName, const std::string &description) {
    if (number > static_cast<uint64_t>(UINT32_MAX)) {
        return true;
    }
    return false;
};

// 需要对齐16的参数需要判断是否大于floorAlign(uint32_max, 16)
template<typename T>
inline bool CheckNumberIsVaild2(const T &number, const std::string &opName, const std::string &description) {
    if (number > ops::FloorAlign(static_cast<uint64_t>(UINT32_MAX), BASIC_ALIGN_16)) {
        return true;
    }
    return false;
};

}
}

#endif // __OP_HOST_MATMUL_STRESS_DETECT_COMMON_H__