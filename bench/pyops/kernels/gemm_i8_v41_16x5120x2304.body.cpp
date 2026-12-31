
template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void bm_gemm_i8_16_5120_2304_aic(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ half* v3, __gm__ uint64_t* v4, __gm__ float* v5) {
  using T = float;

  #if defined(__DAV_CUBE__)
  using Pipe0FixpipeConfig = FixpipeParams<LayoutMode_t::NZ2ND, QuantMode_t::VDEQF16, ReluPreMode::NoRelu>;
  const int64_t v6 = 34816;
  const int64_t v7 = 2048;
  const int64_t v8 = 0;
  const int64_t v9 = 5120;
  const int64_t v10 = 2304;
  const int64_t v11 = 256;
  const int64_t v12 = 128;
  const int64_t v13 = 40;
  const int64_t v14 = 16;
  const int64_t v15 = 9;
  const int64_t v16 = 1;
  const int64_t v17 = 0;
  const int64_t v18 = 4096;
  // pto: %c2v
  const int32_t v19 = 0;
  // pto: %bidx_slot
  int64_t v20 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v21 = (int64_t) v20;
  const int32_t v22 = 0;
  // pto: %off_slot, %slot_b
  auto v23 = TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>(v5 + (int64_t) ((uint64_t) v21 * (uint64_t) v18), v19, v22);
  // pto: %pto0
  const int64_t v24 = 1;
  // pto: %pto0
  const int64_t v25 = 1;
  // pto: %pto0
  const int64_t v26 = 1;
  // pto: %pto0
  int64_t v27 = v14 * v9;
  // pto: %pto0
  int64_t v28 = v26 * v27;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v29 = pto::Shape<1, 1, 1, -1, -1>(v24, v25, v26, v14, v9);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v30 = pto::Stride<-1, -1, -1, -1, -1>(v25 * v28, v28, v27, v9, v16);
  // pto: %pto0
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v31 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v29, v30);
  // pto: %pto1
  const int64_t v32 = 1;
  // pto: %pto1
  const int64_t v33 = 1;
  // pto: %pto1
  const int64_t v34 = 1;
  // pto: %pto1
  int64_t v35 = v9 * v10;
  // pto: %pto1
  int64_t v36 = v34 * v35;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v37 = pto::Shape<1, 1, 1, -1, -1>(v32, v33, v34, v9, v10);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v38 = pto::Stride<-1, -1, -1, -1, -1>(v33 * v36, v36, v35, v10, v16);
  // pto: %pto1
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v39 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v37, v38);
  // pto: %pto2
  const int64_t v40 = 1;
  // pto: %pto2
  const int64_t v41 = 1;
  // pto: %pto2
  const int64_t v42 = 1;
  // pto: %pto2
  int64_t v43 = v16 * v10;
  // pto: %pto2
  int64_t v44 = v42 * v43;
  // pto: %pto2
  pto::Shape<1, 1, 1, -1, -1> v45 = pto::Shape<1, 1, 1, -1, -1>(v40, v41, v42, v16, v10);
  // pto: %pto2
  pto::Stride<-1, -1, -1, -1, -1> v46 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v44, v44, v43, v10, v16);
  // pto: %pto2
  GlobalTensor<uint64_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v47 = GlobalTensor<uint64_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v45, v46);
  // pto: %pto3
  Tile<TileType::Mat, int8_t, 16, 128, BLayout::ColMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v48;
  // pto: %pto3
  uint64_t v49 = (uint64_t) v8;
  TASSIGN(v48, v49);
  // pto: %pto4
  Tile<TileType::Mat, int8_t, 128, 256, BLayout::ColMajor, 128, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v50;
  // pto: %pto4
  uint64_t v51 = (uint64_t) v7;
  TASSIGN(v50, v51);
  // pto: %pto5
  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v52;
  // pto: %pto5
  uint64_t v53 = (uint64_t) v8;
  TASSIGN(v52, v53);
  // pto: %pto6
  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v54;
  // pto: %pto6
  uint64_t v55 = (uint64_t) v8;
  TASSIGN(v54, v55);
  // pto: %pto7
  Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v56;
  // pto: %pto7
  uint64_t v57 = (uint64_t) v8;
  TASSIGN(v56, v57);
  // pto: %pto8
  Tile<TileType::Mat, uint64_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v58;
  // pto: %pto8
  uint64_t v59 = (uint64_t) v6;
  TASSIGN(v58, v59);
  // pto: %pto9
  Tile<TileType::Scaling, uint64_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60;
  // pto: %pto9
  uint64_t v61 = (uint64_t) v8;
  TASSIGN(v60, v61);
  // pto: %pto12
  int64_t v62 = get_block_num();
  // pto: %pto14
  int64_t v63 = (int64_t) v62;
  // pto: %pto15
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  for (int64_t v64 = v21; v64 < v15; v64 += (uint64_t) v63 < (uint64_t) v16 ? v16 : v63) {
    // pto: %pto16
    ;
    int64_t v65 = (int64_t) ((uint64_t) v64 * (uint64_t) v11);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    for (int64_t v66 = v17; v66 < v13; v66 += v16) {
      // pto: %pto17
      ;
      int64_t v67 = (int64_t) ((uint64_t) v66 * (uint64_t) v12);
      // pto: %pto18
      ;
      __gm__ int8_t* v68 = PTOAS__GLOBAL_TENSOR_DATA(v31);
      // pto: %pto18
      ;
      const int64_t v69 = 0;
      // pto: %pto18
      ;
      pto::Shape<1, 1, 1, 16, 128> v70 = pto::Shape<1, 1, 1, 16, 128>();
      // pto: %pto18
      ;
      pto::Stride<81920, 81920, 81920, 5120, 1> v71 = pto::Stride<81920, 81920, 81920, 5120, 1>();
      // pto: %pto18
      ;
      GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 128>, pto::Stride<81920, 81920, 81920, 5120, 1>, pto::Layout::ND> v72 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 128>, pto::Stride<81920, 81920, 81920, 5120, 1>, pto::Layout::ND>(v68 + (v69 + v67), v70, v71);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      TLOAD(v48, v72);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TMOV(v52, v48);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      // pto: %pto19
      ;
      __gm__ int8_t* v73 = PTOAS__GLOBAL_TENSOR_DATA(v39);
      // pto: %pto19
      ;
      const int64_t v74 = 0;
      // pto: %pto19
      ;
      const int64_t v75 = 2304;
      // pto: %pto19
      ;
      pto::Shape<1, 1, 1, 128, 256> v76 = pto::Shape<1, 1, 1, 128, 256>();
      // pto: %pto19
      ;
      pto::Stride<294912, 294912, 294912, 2304, 1> v77 = pto::Stride<294912, 294912, 294912, 2304, 1>();
      // pto: %pto19
      ;
      GlobalTensor<int8_t, pto::Shape<1, 1, 1, 128, 256>, pto::Stride<294912, 294912, 294912, 2304, 1>, pto::Layout::ND> v78 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 128, 256>, pto::Stride<294912, 294912, 294912, 2304, 1>, pto::Layout::ND>(v73 + (v74 + v67 * v75 + v65), v76, v77);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      TLOAD(v50, v78);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      TMOV(v54, v50);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      // pto: %pto20
      ;
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (v66 == v17) {
        TMATMUL(v56, v52, v54);
      } else {
        TMATMUL_ACC(v56, v56, v52, v54);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    };
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    // pto: %pto21
    ;
    __gm__ uint64_t* v79 = PTOAS__GLOBAL_TENSOR_DATA(v47);
    // pto: %pto21
    ;
    const int64_t v80 = 0;
    // pto: %pto21
    ;
    pto::Shape<1, 1, 1, 1, 256> v81 = pto::Shape<1, 1, 1, 1, 256>();
    // pto: %pto21
    ;
    pto::Stride<2304, 2304, 2304, 2304, 1> v82 = pto::Stride<2304, 2304, 2304, 2304, 1>();
    // pto: %pto21
    ;
    GlobalTensor<uint64_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v83 = GlobalTensor<uint64_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v79 + (v80 + v65), v81, v82);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    TLOAD(v58, v83);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    TMOV(v60, v58);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    SET_QUANT_VECTOR(v60);
    TPUSH<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, Pipe0FixpipeConfig>(v23, v56);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void bm_gemm_i8_16_5120_2304_aiv(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ half* v3, __gm__ uint64_t* v4, __gm__ float* v5) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v6 = 4096;
  // pto: %c1
  const int64_t v7 = 1;
  // pto: %c9
  const int64_t v8 = 9;
  // pto: %c16
  const int64_t v9 = 16;
  // pto: %c256
  const int64_t v10 = 256;
  // pto: %c2304
  const int64_t v11 = 2304;
  // pto: %c2v
  const int32_t v12 = 0;
  // pto: %bidx_slot
  int64_t v13 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v14 = (int64_t) v13;
  const int32_t v15 = 0;
  // pto: %off_slot, %slot_b
  auto v16 = TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>(v5 + (int64_t) ((uint64_t) v14 * (uint64_t) v6), v12, v15);
  // pto: %out_tv
  const int64_t v17 = 1;
  // pto: %out_tv
  const int64_t v18 = 1;
  // pto: %out_tv
  const int64_t v19 = 1;
  // pto: %out_tv
  int64_t v20 = v9 * v11;
  // pto: %out_tv
  int64_t v21 = v19 * v20;
  // pto: %out_tv
  pto::Shape<1, 1, 1, -1, -1> v22 = pto::Shape<1, 1, 1, -1, -1>(v17, v18, v19, v9, v11);
  // pto: %out_tv
  pto::Stride<-1, -1, -1, -1, -1> v23 = pto::Stride<-1, -1, -1, -1, -1>(v18 * v21, v21, v20, v11, v7);
  // pto: %out_tv
  GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v24 = GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v22, v23);
  // pto: %bnum
  int64_t v25 = get_block_num();
  // pto: %bnum_i
  int64_t v26 = (int64_t) v25;
  // pto: %bmax
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  for (int64_t v27 = v14; v27 < v8; v27 += (uint64_t) v26 < (uint64_t) v7 ? v7 : v26) {
    // pto: %out_part
    ;
    __gm__ half* v28 = PTOAS__GLOBAL_TENSOR_DATA(v24);
    // pto: %out_part
    ;
    const int64_t v29 = 0;
    // pto: %out_part
    ;
    pto::Shape<1, 1, 1, 16, 256> v30 = pto::Shape<1, 1, 1, 16, 256>();
    // pto: %out_part
    ;
    pto::Stride<36864, 36864, 36864, 2304, 1> v31 = pto::Stride<36864, 36864, 36864, 2304, 1>();
    // pto: %n_off, %out_part
    ;
    GlobalTensor<half, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<36864, 36864, 36864, 2304, 1>, pto::Layout::ND> v32 = GlobalTensor<half, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<36864, 36864, 36864, 2304, 1>, pto::Layout::ND>(v28 + (v29 + (int64_t) ((uint64_t) v27 * (uint64_t) v10)), v30, v31);
    // pto: %recv
    ;
    Tile<TileType::Vec, half, 16, 256, BLayout::RowMajor, 16, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v33;
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    TPOP<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, Tile<TileType::Vec, half, 16, 256, BLayout::RowMajor, 16, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v16, v33);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(v32, v33);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v16);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}