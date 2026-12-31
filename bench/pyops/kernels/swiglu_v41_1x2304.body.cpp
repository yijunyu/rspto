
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

static __aicore__ void bm_swiglu_1_2304(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 36864;
  const int64_t v5 = 27648;
  const int64_t v6 = 18432;
  const int64_t v7 = 9216;
  const int64_t v8 = 0;
  const float v9 = 1.0f;
  const float v10 = -1.0f;
  // pto: %c1
  const int64_t v11 = 1;
  // pto: %c2304
  const int64_t v12 = 2304;
  // pto: %pto0
  const int64_t v13 = 1;
  // pto: %pto0
  const int64_t v14 = 1;
  // pto: %pto0
  const int64_t v15 = 1;
  // pto: %pto0
  int64_t v16 = v11 * v12;
  // pto: %pto0
  int64_t v17 = v15 * v16;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v18 = pto::Shape<1, 1, 1, -1, -1>(v13, v14, v15, v11, v12);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v19 = pto::Stride<-1, -1, -1, -1, -1>(v14 * v17, v17, v16, v12, v11);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v20 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v18, v19);
  // pto: %pto1
  __gm__ float* v21 = PTOAS__GLOBAL_TENSOR_DATA(v20);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 2304> v22 = pto::Shape<1, 1, 1, 1, 2304>();
  // pto: %pto1
  pto::Stride<2304, 2304, 2304, 2304, 1> v23 = pto::Stride<2304, 2304, 2304, 2304, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v24 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v21, v22, v23);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 2304, BLayout::RowMajor, 1, 2304, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v25;
  // pto: %pto2
  uint64_t v26 = (uint64_t) v8;
  TASSIGN(v25, v26);
  TLOAD(v25, v24);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto3
  const int64_t v27 = 1;
  // pto: %pto3
  const int64_t v28 = 1;
  // pto: %pto3
  const int64_t v29 = 1;
  // pto: %pto3
  int64_t v30 = v11 * v12;
  // pto: %pto3
  int64_t v31 = v29 * v30;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v32 = pto::Shape<1, 1, 1, -1, -1>(v27, v28, v29, v11, v12);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v33 = pto::Stride<-1, -1, -1, -1, -1>(v28 * v31, v31, v30, v12, v11);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v34 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v32, v33);
  // pto: %pto4
  __gm__ float* v35 = PTOAS__GLOBAL_TENSOR_DATA(v34);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 2304> v36 = pto::Shape<1, 1, 1, 1, 2304>();
  // pto: %pto4
  pto::Stride<2304, 2304, 2304, 2304, 1> v37 = pto::Stride<2304, 2304, 2304, 2304, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v38 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v35, v36, v37);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 2304, BLayout::RowMajor, 1, 2304, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v39;
  // pto: %pto5
  uint64_t v40 = (uint64_t) v7;
  TASSIGN(v39, v40);
  TLOAD(v39, v38);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto8
  Tile<TileType::Vec, float, 1, 2304, BLayout::RowMajor, 1, 2304, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v41;
  // pto: %pto8
  uint64_t v42 = (uint64_t) v6;
  TASSIGN(v41, v42);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMULS(v41, v25, v10);
  TEXP(v41, v41);
  TADDS(v41, v41, v9);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 2304, BLayout::RowMajor, 1, 2304, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v43;
  // pto: %pto9
  uint64_t v44 = (uint64_t) v5;
  TASSIGN(v43, v44);
  TDIV(v43, v25, v41);
  // pto: %pto10
  Tile<TileType::Vec, float, 1, 2304, BLayout::RowMajor, 1, 2304, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
  // pto: %pto10
  uint64_t v46 = (uint64_t) v4;
  TASSIGN(v45, v46);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v45, v43, v39);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto11
  const int64_t v47 = 1;
  // pto: %pto11
  const int64_t v48 = 1;
  // pto: %pto11
  const int64_t v49 = 1;
  // pto: %pto11
  int64_t v50 = v11 * v12;
  // pto: %pto11
  int64_t v51 = v49 * v50;
  // pto: %pto11
  pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v11, v12);
  // pto: %pto11
  pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v12, v11);
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v52, v53);
  // pto: %pto12
  __gm__ float* v55 = PTOAS__GLOBAL_TENSOR_DATA(v54);
  // pto: %pto12
  pto::Shape<1, 1, 1, 1, 2304> v56 = pto::Shape<1, 1, 1, 1, 2304>();
  // pto: %pto12
  pto::Stride<2304, 2304, 2304, 2304, 1> v57 = pto::Stride<2304, 2304, 2304, 2304, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v58 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2304>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v55, v56, v57);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v58, v45);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}