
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

static __aicore__ void bm_rope_8_64(__gm__ float* v1, __gm__ float* v2) {
  using T = float;
  const int64_t v3 = 2048;
  const int64_t v4 = 0;
  const float v5 = 1.0f;
  // pto: %c1
  const int64_t v6 = 1;
  // pto: %c8
  const int64_t v7 = 8;
  // pto: %c64
  const int64_t v8 = 64;
  // pto: %pto0
  const int64_t v9 = 1;
  // pto: %pto0
  const int64_t v10 = 1;
  // pto: %pto0
  const int64_t v11 = 1;
  // pto: %pto0
  int64_t v12 = v7 * v8;
  // pto: %pto0
  int64_t v13 = v11 * v12;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v14 = pto::Shape<1, 1, 1, -1, -1>(v9, v10, v11, v7, v8);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v15 = pto::Stride<-1, -1, -1, -1, -1>(v10 * v13, v13, v12, v8, v6);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v16 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v14, v15);
  // pto: %pto1
  __gm__ float* v17 = PTOAS__GLOBAL_TENSOR_DATA(v16);
  // pto: %pto1
  pto::Shape<1, 1, 1, 8, 64> v18 = pto::Shape<1, 1, 1, 8, 64>();
  // pto: %pto1
  pto::Stride<512, 512, 512, 64, 1> v19 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 64>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v20 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 64>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v17, v18, v19);
  // pto: %pto2
  Tile<TileType::Vec, float, 8, 64, BLayout::RowMajor, 8, 64, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v21;
  // pto: %pto2
  uint64_t v22 = (uint64_t) v4;
  TASSIGN(v21, v22);
  TLOAD(v21, v20);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto3
  Tile<TileType::Vec, float, 8, 64, BLayout::RowMajor, 8, 64, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v23;
  // pto: %pto3
  uint64_t v24 = (uint64_t) v3;
  TASSIGN(v23, v24);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMULS(v23, v21, v5);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto5
  const int64_t v25 = 1;
  // pto: %pto5
  const int64_t v26 = 1;
  // pto: %pto5
  const int64_t v27 = 1;
  // pto: %pto5
  int64_t v28 = v7 * v8;
  // pto: %pto5
  int64_t v29 = v27 * v28;
  // pto: %pto5
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v7, v8);
  // pto: %pto5
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v8, v6);
  // pto: %pto5
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v30, v31);
  // pto: %pto6
  __gm__ float* v33 = PTOAS__GLOBAL_TENSOR_DATA(v32);
  // pto: %pto6
  pto::Shape<1, 1, 1, 8, 64> v34 = pto::Shape<1, 1, 1, 8, 64>();
  // pto: %pto6
  pto::Stride<512, 512, 512, 64, 1> v35 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 64>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v36 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 64>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v33, v34, v35);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v36, v23);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}