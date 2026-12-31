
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

static __aicore__ void bm_gemm_f16_16_5120_12928_aic(__gm__ half* v1, __gm__ half* v2, __gm__ half* v3, __gm__ float* v4) {
  using T = float;

  #if defined(__DAV_CUBE__)
  using Pipe0FixpipeConfig = FixpipeParams<LayoutMode_t::NZ2ND, QuantMode_t::F322F16, ReluPreMode::NoRelu>;
  const int64_t v5 = 8192;
  const int64_t v6 = 0;
  const int64_t v7 = 12928;
  const int64_t v8 = 5120;
  const int64_t v9 = 256;
  const int64_t v10 = 202;
  const int64_t v11 = 64;
  const int64_t v12 = 20;
  const int64_t v13 = 16;
  const int64_t v14 = 1;
  const int64_t v15 = 0;
  const int64_t v16 = 1024;
  // pto: %c2v
  const int32_t v17 = 0;
  // pto: %bidx_slot
  int64_t v18 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v19 = (int64_t) v18;
  const int32_t v20 = 0;
  // pto: %off_slot, %slot_b
  auto v21 = TPipe<0, Direction::DIR_C2V, 2048, 2, 2, true>(v4 + (int64_t) ((uint64_t) v19 * (uint64_t) v16), v17, v20);
  // pto: %pto0
  const int64_t v22 = 1;
  // pto: %pto0
  const int64_t v23 = 1;
  // pto: %pto0
  const int64_t v24 = 1;
  // pto: %pto0
  int64_t v25 = v13 * v8;
  // pto: %pto0
  int64_t v26 = v24 * v25;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v13, v8);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v8, v14);
  // pto: %pto0
  GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v27, v28);
  // pto: %pto1
  const int64_t v30 = 1;
  // pto: %pto1
  const int64_t v31 = 1;
  // pto: %pto1
  const int64_t v32 = 1;
  // pto: %pto1
  int64_t v33 = v8 * v7;
  // pto: %pto1
  int64_t v34 = v32 * v33;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v35 = pto::Shape<1, 1, 1, -1, -1>(v30, v31, v32, v8, v7);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v36 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v34, v34, v33, v7, v14);
  // pto: %pto1
  GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v37 = GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v35, v36);
  // pto: %pto2
  Tile<TileType::Mat, half, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v38;
  // pto: %pto2
  uint64_t v39 = (uint64_t) v6;
  TASSIGN(v38, v39);
  // pto: %pto3
  Tile<TileType::Mat, half, 256, 64, BLayout::ColMajor, 256, 64, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v40;
  // pto: %pto3
  uint64_t v41 = (uint64_t) v5;
  TASSIGN(v40, v41);
  // pto: %pto4
  Tile<TileType::Left, half, 16, 256, BLayout::RowMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v42;
  // pto: %pto4
  uint64_t v43 = (uint64_t) v6;
  TASSIGN(v42, v43);
  // pto: %pto5
  Tile<TileType::Right, half, 256, 64, BLayout::RowMajor, 256, 64, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v44;
  // pto: %pto5
  uint64_t v45 = (uint64_t) v6;
  TASSIGN(v44, v45);
  // pto: %pto6
  Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 16, 64, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v46;
  // pto: %pto6
  uint64_t v47 = (uint64_t) v6;
  TASSIGN(v46, v47);
  // pto: %pto9
  int64_t v48 = get_block_num();
  // pto: %pto11
  int64_t v49 = (int64_t) v48;
  // pto: %pto12
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  for (int64_t v50 = v19; v50 < v10; v50 += (uint64_t) v49 < (uint64_t) v14 ? v14 : v49) {
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    for (int64_t v51 = v15; v51 < v12; v51 += v14) {
      // pto: %pto14
      ;
      int64_t v52 = (int64_t) ((uint64_t) v51 * (uint64_t) v9);
      // pto: %pto15
      ;
      __gm__ half* v53 = PTOAS__GLOBAL_TENSOR_DATA(v29);
      // pto: %pto15
      ;
      const int64_t v54 = 0;
      // pto: %pto15
      ;
      pto::Shape<1, 1, 1, 16, 256> v55 = pto::Shape<1, 1, 1, 16, 256>();
      // pto: %pto15
      ;
      pto::Stride<81920, 81920, 81920, 5120, 1> v56 = pto::Stride<81920, 81920, 81920, 5120, 1>();
      // pto: %pto15
      ;
      GlobalTensor<half, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<81920, 81920, 81920, 5120, 1>, pto::Layout::ND> v57 = GlobalTensor<half, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<81920, 81920, 81920, 5120, 1>, pto::Layout::ND>(v53 + (v54 + v52), v55, v56);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      TLOAD(v38, v57);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TMOV(v42, v38);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      // pto: %pto16
      ;
      __gm__ half* v58 = PTOAS__GLOBAL_TENSOR_DATA(v37);
      // pto: %pto16
      ;
      const int64_t v59 = 0;
      // pto: %pto16
      ;
      const int64_t v60 = 12928;
      // pto: %pto16
      ;
      pto::Shape<1, 1, 1, 256, 64> v61 = pto::Shape<1, 1, 1, 256, 64>();
      // pto: %pto16
      ;
      pto::Stride<3309568, 3309568, 3309568, 12928, 1> v62 = pto::Stride<3309568, 3309568, 3309568, 12928, 1>();
      // pto: %pto16, %pto13
      ;
      GlobalTensor<half, pto::Shape<1, 1, 1, 256, 64>, pto::Stride<3309568, 3309568, 3309568, 12928, 1>, pto::Layout::ND> v63 = GlobalTensor<half, pto::Shape<1, 1, 1, 256, 64>, pto::Stride<3309568, 3309568, 3309568, 12928, 1>, pto::Layout::ND>(v58 + (v59 + v52 * v60 + (int64_t) ((uint64_t) v50 * (uint64_t) v11)), v61, v62);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      TLOAD(v40, v63);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      TMOV(v44, v40);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      // pto: %pto17
      ;
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (v51 == v15) {
        TMATMUL(v46, v42, v44);
      } else {
        TMATMUL_ACC(v46, v46, v42, v44);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    };
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TPUSH<TPipe<0, Direction::DIR_C2V, 2048, 2, 2, true>, Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 16, 64, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, Pipe0FixpipeConfig>(v21, v46);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void bm_gemm_f16_16_5120_12928_aiv(__gm__ half* v1, __gm__ half* v2, __gm__ half* v3, __gm__ float* v4) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v5 = 1024;
  // pto: %c1
  const int64_t v6 = 1;
  // pto: %c16
  const int64_t v7 = 16;
  // pto: %c64
  const int64_t v8 = 64;
  // pto: %c202
  const int64_t v9 = 202;
  // pto: %c12928
  const int64_t v10 = 12928;
  // pto: %c2v
  const int32_t v11 = 0;
  // pto: %bidx_slot
  int64_t v12 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v13 = (int64_t) v12;
  const int32_t v14 = 0;
  // pto: %off_slot, %slot_b
  auto v15 = TPipe<0, Direction::DIR_C2V, 2048, 2, 2, true>(v4 + (int64_t) ((uint64_t) v13 * (uint64_t) v5), v11, v14);
  // pto: %out_tv
  const int64_t v16 = 1;
  // pto: %out_tv
  const int64_t v17 = 1;
  // pto: %out_tv
  const int64_t v18 = 1;
  // pto: %out_tv
  int64_t v19 = v7 * v10;
  // pto: %out_tv
  int64_t v20 = v18 * v19;
  // pto: %out_tv
  pto::Shape<1, 1, 1, -1, -1> v21 = pto::Shape<1, 1, 1, -1, -1>(v16, v17, v18, v7, v10);
  // pto: %out_tv
  pto::Stride<-1, -1, -1, -1, -1> v22 = pto::Stride<-1, -1, -1, -1, -1>(v17 * v20, v20, v19, v10, v6);
  // pto: %out_tv
  GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v23 = GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v21, v22);
  // pto: %bnum
  int64_t v24 = get_block_num();
  // pto: %bnum_i
  int64_t v25 = (int64_t) v24;
  // pto: %bmax
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  for (int64_t v26 = v13; v26 < v9; v26 += (uint64_t) v25 < (uint64_t) v6 ? v6 : v25) {
    // pto: %out_part
    ;
    __gm__ half* v27 = PTOAS__GLOBAL_TENSOR_DATA(v23);
    // pto: %out_part
    ;
    const int64_t v28 = 0;
    // pto: %out_part
    ;
    pto::Shape<1, 1, 1, 16, 64> v29 = pto::Shape<1, 1, 1, 16, 64>();
    // pto: %out_part
    ;
    pto::Stride<206848, 206848, 206848, 12928, 1> v30 = pto::Stride<206848, 206848, 206848, 12928, 1>();
    // pto: %n_off, %out_part
    ;
    GlobalTensor<half, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<206848, 206848, 206848, 12928, 1>, pto::Layout::ND> v31 = GlobalTensor<half, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<206848, 206848, 206848, 12928, 1>, pto::Layout::ND>(v27 + (v28 + (int64_t) ((uint64_t) v26 * (uint64_t) v8)), v29, v30);
    // pto: %recv
    ;
    Tile<TileType::Vec, half, 16, 64, BLayout::RowMajor, 16, 64, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v32;
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    TPOP<TPipe<0, Direction::DIR_C2V, 2048, 2, 2, true>, Tile<TileType::Vec, half, 16, 64, BLayout::RowMajor, 16, 64, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v15, v32);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(v31, v32);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v15);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}