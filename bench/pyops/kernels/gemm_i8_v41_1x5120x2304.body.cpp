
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

static __aicore__ void bm_gemm_i8_1_5120_2304_aic(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ half* v3, __gm__ uint64_t* v4, __gm__ float* v5) {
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
  const int64_t v14 = 9;
  const int64_t v15 = 1;
  const int64_t v16 = 0;
  const int64_t v17 = 4096;
  // pto: %c2v
  const int32_t v18 = 512;
  // pto: %bidx_slot
  int64_t v19 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v20 = (int64_t) v19;
  const int32_t v21 = 0;
  // pto: %off_slot, %slot_b
  auto v22 = TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>(v5 + (int64_t) ((uint64_t) v20 * (uint64_t) v17), v18, v21);
  // pto: %pto0
  const int64_t v23 = 1;
  // pto: %pto0
  const int64_t v24 = 1;
  // pto: %pto0
  const int64_t v25 = 1;
  // pto: %pto0
  int64_t v26 = v15 * v9;
  // pto: %pto0
  int64_t v27 = v25 * v26;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v28 = pto::Shape<1, 1, 1, -1, -1>(v23, v24, v25, v15, v9);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v29 = pto::Stride<-1, -1, -1, -1, -1>(v24 * v27, v27, v26, v9, v15);
  // pto: %pto0
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v30 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v28, v29);
  // pto: %pto1
  const int64_t v31 = 1;
  // pto: %pto1
  const int64_t v32 = 1;
  // pto: %pto1
  const int64_t v33 = 1;
  // pto: %pto1
  int64_t v34 = v9 * v10;
  // pto: %pto1
  int64_t v35 = v33 * v34;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v36 = pto::Shape<1, 1, 1, -1, -1>(v31, v32, v33, v9, v10);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v37 = pto::Stride<-1, -1, -1, -1, -1>(v32 * v35, v35, v34, v10, v15);
  // pto: %pto1
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v38 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v36, v37);
  // pto: %pto2
  const int64_t v39 = 1;
  // pto: %pto2
  const int64_t v40 = 1;
  // pto: %pto2
  const int64_t v41 = 1;
  // pto: %pto2
  int64_t v42 = v15 * v10;
  // pto: %pto2
  int64_t v43 = v41 * v42;
  // pto: %pto2
  pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v15, v10);
  // pto: %pto2
  pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v10, v15);
  // pto: %pto2
  GlobalTensor<uint64_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<uint64_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v44, v45);
  // pto: %pto3
  Tile<TileType::Mat, int8_t, 16, 128, BLayout::ColMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v47;
  // pto: %pto3
  uint64_t v48 = (uint64_t) v8;
  TASSIGN(v47, v48);
  // pto: %pto4
  Tile<TileType::Mat, int8_t, 128, 256, BLayout::ColMajor, 128, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v49;
  // pto: %pto4
  uint64_t v50 = (uint64_t) v7;
  TASSIGN(v49, v50);
  // pto: %pto5
  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v51;
  // pto: %pto5
  uint64_t v52 = (uint64_t) v8;
  TASSIGN(v51, v52);
  // pto: %pto6
  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v53;
  // pto: %pto6
  uint64_t v54 = (uint64_t) v8;
  TASSIGN(v53, v54);
  // pto: %pto7
  Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v55;
  // pto: %pto7
  uint64_t v56 = (uint64_t) v8;
  TASSIGN(v55, v56);
  // pto: %pto8
  Tile<TileType::Mat, uint64_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v57;
  // pto: %pto8
  uint64_t v58 = (uint64_t) v6;
  TASSIGN(v57, v58);
  // pto: %pto9
  Tile<TileType::Scaling, uint64_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59;
  // pto: %pto9
  uint64_t v60 = (uint64_t) v8;
  TASSIGN(v59, v60);
  // pto: %pto12
  int64_t v61 = get_block_num();
  // pto: %pto14
  int64_t v62 = (int64_t) v61;
  // pto: %pto15
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  for (int64_t v63 = v20; v63 < v14; v63 += (uint64_t) v62 < (uint64_t) v15 ? v15 : v62) {
    // pto: %pto16
    ;
    int64_t v64 = (int64_t) ((uint64_t) v63 * (uint64_t) v11);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    for (int64_t v65 = v16; v65 < v13; v65 += v15) {
      // pto: %pto17
      ;
      int64_t v66 = (int64_t) ((uint64_t) v65 * (uint64_t) v12);
      // pto: %pto18
      ;
      __gm__ int8_t* v67 = PTOAS__GLOBAL_TENSOR_DATA(v30);
      // pto: %pto18
      ;
      const int64_t v68 = 0;
      // pto: %pto18
      ;
      pto::Shape<1, 1, 1, 1, 128> v69 = pto::Shape<1, 1, 1, 1, 128>();
      // pto: %pto18
      ;
      pto::Stride<5120, 5120, 5120, 5120, 1> v70 = pto::Stride<5120, 5120, 5120, 5120, 1>();
      // pto: %pto18
      ;
      GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<5120, 5120, 5120, 5120, 1>, pto::Layout::ND> v71 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<5120, 5120, 5120, 5120, 1>, pto::Layout::ND>(v67 + (v68 + v66), v69, v70);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      TLOAD(v47, v71);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TMOV(v51, v47);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      // pto: %pto19
      ;
      __gm__ int8_t* v72 = PTOAS__GLOBAL_TENSOR_DATA(v38);
      // pto: %pto19
      ;
      const int64_t v73 = 0;
      // pto: %pto19
      ;
      const int64_t v74 = 2304;
      // pto: %pto19
      ;
      pto::Shape<1, 1, 1, 128, 256> v75 = pto::Shape<1, 1, 1, 128, 256>();
      // pto: %pto19
      ;
      pto::Stride<294912, 294912, 294912, 2304, 1> v76 = pto::Stride<294912, 294912, 294912, 2304, 1>();
      // pto: %pto19
      ;
      GlobalTensor<int8_t, pto::Shape<1, 1, 1, 128, 256>, pto::Stride<294912, 294912, 294912, 2304, 1>, pto::Layout::ND> v77 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 128, 256>, pto::Stride<294912, 294912, 294912, 2304, 1>, pto::Layout::ND>(v72 + (v73 + v66 * v74 + v64), v75, v76);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      TLOAD(v49, v77);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      TMOV(v53, v49);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      // pto: %pto20
      ;
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (v65 == v16) {
        TMATMUL(v55, v51, v53);
      } else {
        TMATMUL_ACC(v55, v55, v51, v53);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    };
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    // pto: %pto21
    ;
    __gm__ uint64_t* v78 = PTOAS__GLOBAL_TENSOR_DATA(v46);
    // pto: %pto21
    ;
    const int64_t v79 = 0;
    // pto: %pto21
    ;
    pto::Shape<1, 1, 1, 1, 256> v80 = pto::Shape<1, 1, 1, 1, 256>();
    // pto: %pto21
    ;
    pto::Stride<2304, 2304, 2304, 2304, 1> v81 = pto::Stride<2304, 2304, 2304, 2304, 1>();
    // pto: %pto21
    ;
    GlobalTensor<uint64_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v82 = GlobalTensor<uint64_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v78 + (v79 + v64), v80, v81);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    TLOAD(v57, v82);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    TMOV(v59, v57);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    SET_QUANT_VECTOR(v59);
    TPUSH<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, Pipe0FixpipeConfig>(v22, v55);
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

static __aicore__ void bm_gemm_i8_1_5120_2304_aiv(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ half* v3, __gm__ uint64_t* v4, __gm__ float* v5) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v6 = 0;
  const int64_t v7 = 4096;
  // pto: %c0
  const int64_t v8 = 0;
  // pto: %c1
  const int64_t v9 = 1;
  // pto: %c9
  const int64_t v10 = 9;
  // pto: %c256
  const int64_t v11 = 256;
  // pto: %c2304
  const int64_t v12 = 2304;
  // pto: %c2v
  const int32_t v13 = 512;
  // pto: %bidx_slot
  int64_t v14 = get_block_idx();
  // pto: %bidx_slot_i
  int64_t v15 = (int64_t) v14;
  const int32_t v16 = 0;
  // pto: %off_slot, %slot_b
  auto v17 = TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>(v5 + (int64_t) ((uint64_t) v15 * (uint64_t) v7), v13, v16);
  // pto: %out_tv
  const int64_t v18 = 1;
  // pto: %out_tv
  const int64_t v19 = 1;
  // pto: %out_tv
  const int64_t v20 = 1;
  // pto: %out_tv
  int64_t v21 = v9 * v12;
  // pto: %out_tv
  int64_t v22 = v20 * v21;
  // pto: %out_tv
  pto::Shape<1, 1, 1, -1, -1> v23 = pto::Shape<1, 1, 1, -1, -1>(v18, v19, v20, v9, v12);
  // pto: %out_tv
  pto::Stride<-1, -1, -1, -1, -1> v24 = pto::Stride<-1, -1, -1, -1, -1>(v19 * v22, v22, v21, v12, v9);
  // pto: %out_tv
  GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v25 = GlobalTensor<half, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v23, v24);
  // pto: %bnum
  int64_t v26 = get_block_num();
  // pto: %bnum_i
  int64_t v27 = (int64_t) v26;
  // pto: %bmax
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v28 = v15; v28 < v10; v28 += (uint64_t) v27 < (uint64_t) v9 ? v9 : v27) {
    // pto: %out_part
    ;
    __gm__ half* v29 = PTOAS__GLOBAL_TENSOR_DATA(v25);
    // pto: %out_part
    ;
    const int64_t v30 = 0;
    // pto: %out_part
    ;
    pto::Shape<1, 1, 1, 1, 256> v31 = pto::Shape<1, 1, 1, 1, 256>();
    // pto: %out_part
    ;
    pto::Stride<2304, 2304, 2304, 2304, 1> v32 = pto::Stride<2304, 2304, 2304, 2304, 1>();
    // pto: %n_off, %out_part
    ;
    GlobalTensor<half, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v33 = GlobalTensor<half, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v29 + (v30 + (int64_t) ((uint64_t) v28 * (uint64_t) v11)), v31, v32);
    // pto: %recv
    ;
    Tile<TileType::Vec, half, 16, 256, BLayout::RowMajor, 16, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v34;
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TPOP<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, Tile<TileType::Vec, half, 16, 256, BLayout::RowMajor, 16, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v17, v34);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %recv_m
    ;
    Tile<TileType::Vec, half, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v35;
    // pto: %recv_m
    ;
    uint64_t v36 = (uint64_t) v6;
    TASSIGN(v35, v36);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    uint16_t v37 = static_cast<uint16_t>(v8);
    uint16_t v38 = static_cast<uint16_t>(v8);
    TEXTRACT(v35, v34, v37, v38);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v33, v35);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v17);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}