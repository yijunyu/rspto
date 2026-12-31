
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

static __aicore__ void bm_quant_i8_8_5120(__gm__ float* v1, __gm__ float* v2, __gm__ int8_t* v3) {
  using T = float;
  const int64_t v4 = 41216;
  const int64_t v5 = 102912;
  const int64_t v6 = 82432;
  const int64_t v7 = 41472;
  const int64_t v8 = 40960;
  const int64_t v9 = 0;
  const int64_t v10 = 0;
  const int64_t v11 = 1;
  // pto: %c8
  const int64_t v12 = 8;
  const int64_t v13 = 1280;
  // pto: %c5120
  const int64_t v14 = 5120;
  // pto: %n_iters
  const int64_t v15 = 4;
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v16 = v10; v16 < v15; v16 += v11) {
    // pto: %n_off
    ;
    int64_t v17 = (int64_t) ((uint64_t) v16 * (uint64_t) v13);
    // pto: %pto0
    ;
    const int64_t v18 = 1;
    // pto: %pto0
    ;
    const int64_t v19 = 1;
    // pto: %pto0
    ;
    const int64_t v20 = 1;
    // pto: %pto0
    ;
    int64_t v21 = v12 * v14;
    // pto: %pto0
    ;
    int64_t v22 = v20 * v21;
    // pto: %pto0
    ;
    pto::Shape<1, 1, 1, -1, -1> v23 = pto::Shape<1, 1, 1, -1, -1>(v18, v19, v20, v12, v14);
    // pto: %pto0
    ;
    pto::Stride<-1, -1, -1, -1, -1> v24 = pto::Stride<-1, -1, -1, -1, -1>(v19 * v22, v22, v21, v14, v11);
    // pto: %pto0
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v25 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v23, v24);
    // pto: %pto1
    ;
    __gm__ float* v26 = PTOAS__GLOBAL_TENSOR_DATA(v25);
    // pto: %pto1
    ;
    const int64_t v27 = 0;
    // pto: %pto1
    ;
    pto::Shape<1, 1, 1, 8, 1280> v28 = pto::Shape<1, 1, 1, 8, 1280>();
    // pto: %pto1
    ;
    pto::Stride<40960, 40960, 40960, 5120, 1> v29 = pto::Stride<40960, 40960, 40960, 5120, 1>();
    // pto: %pto1
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v26 + (v27 + v17), v28, v29);
    // pto: %pto2
    ;
    Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
    // pto: %pto2
    ;
    uint64_t v32 = (uint64_t) v9;
    TASSIGN(v31, v32);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v31, v30);
    // pto: %pto3
    ;
    const int64_t v33 = 1;
    // pto: %pto3
    ;
    const int64_t v34 = 1;
    // pto: %pto3
    ;
    const int64_t v35 = 1;
    // pto: %pto3
    ;
    int64_t v36 = v11 * v11;
    // pto: %pto3
    ;
    int64_t v37 = v35 * v36;
    // pto: %pto3
    ;
    pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v11, v11);
    // pto: %pto3
    ;
    pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v11, v11);
    // pto: %pto3
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v38, v39);
    // pto: %pto4
    ;
    __gm__ float* v41 = PTOAS__GLOBAL_TENSOR_DATA(v40);
    // pto: %pto4
    ;
    pto::Shape<1, 1, 1, 1, 1> v42 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto4
    ;
    pto::Stride<1, 1, 1, 1, 1> v43 = pto::Stride<1, 1, 1, 1, 1>();
    // pto: %pto4
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v41, v42, v43);
    // pto: %pto5
    ;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
    // pto: %pto5
    ;
    uint64_t v46 = (uint64_t) v8;
    TASSIGN(v45, v46);
    TLOAD(v45, v44);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto6
    ;
    Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v47;
    // pto: %pto6
    ;
    uint64_t v48 = (uint64_t) v7;
    TASSIGN(v47, v48);
    // pto: %pto7
    ;
    Tile<TileType::Vec, half, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v49;
    // pto: %pto7
    ;
    uint64_t v50 = (uint64_t) v6;
    TASSIGN(v49, v50);
    // pto: %pto8
    ;
    Tile<TileType::Vec, int8_t, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v51;
    // pto: %pto8
    ;
    uint64_t v52 = (uint64_t) v5;
    TASSIGN(v51, v52);
    // pto: %pto9
    ;
    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v53;
    // pto: %pto9
    ;
    uint64_t v54 = (uint64_t) v4;
    TASSIGN(v53, v54);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCOLEXPAND(v53, v45);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v47, v31, v53);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RoundMode v55 = RoundMode::CAST_RINT;
    SaturationMode v56 = SaturationMode::ON;
    TCVT(v49, v47, v55, v56);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    RoundMode v57 = RoundMode::CAST_RINT;
    SaturationMode v58 = SaturationMode::ON;
    TCVT(v51, v49, v57, v58);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto10
    ;
    const int64_t v59 = 1;
    // pto: %pto10
    ;
    const int64_t v60 = 1;
    // pto: %pto10
    ;
    const int64_t v61 = 1;
    // pto: %pto10
    ;
    int64_t v62 = v12 * v14;
    // pto: %pto10
    ;
    int64_t v63 = v61 * v62;
    // pto: %pto10
    ;
    pto::Shape<1, 1, 1, -1, -1> v64 = pto::Shape<1, 1, 1, -1, -1>(v59, v60, v61, v12, v14);
    // pto: %pto10
    ;
    pto::Stride<-1, -1, -1, -1, -1> v65 = pto::Stride<-1, -1, -1, -1, -1>(v60 * v63, v63, v62, v14, v11);
    // pto: %pto10
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v66 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v64, v65);
    // pto: %pto11
    ;
    __gm__ int8_t* v67 = PTOAS__GLOBAL_TENSOR_DATA(v66);
    // pto: %pto11
    ;
    const int64_t v68 = 0;
    // pto: %pto11
    ;
    pto::Shape<1, 1, 1, 8, 1280> v69 = pto::Shape<1, 1, 1, 8, 1280>();
    // pto: %pto11
    ;
    pto::Stride<40960, 40960, 40960, 5120, 1> v70 = pto::Stride<40960, 40960, 40960, 5120, 1>();
    // pto: %pto11
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v71 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v67 + (v68 + v17), v69, v70);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v71, v51);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}