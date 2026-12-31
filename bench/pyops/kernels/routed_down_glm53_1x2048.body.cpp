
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

static __aicore__ void glm53_routed_down_2048(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 32768;
  const int64_t v5 = 24576;
  const int64_t v6 = 16384;
  const int64_t v7 = 8192;
  const int64_t v8 = 0;
  // pto: %c1
  const int64_t v9 = 1;
  // pto: %c2048
  const int64_t v10 = 2048;
  // pto: %pto0
  const int64_t v11 = 1;
  // pto: %pto0
  const int64_t v12 = 1;
  // pto: %pto0
  const int64_t v13 = 1;
  // pto: %pto0
  int64_t v14 = v9 * v10;
  // pto: %pto0
  int64_t v15 = v13 * v14;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v16 = pto::Shape<1, 1, 1, -1, -1>(v11, v12, v13, v9, v10);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v17 = pto::Stride<-1, -1, -1, -1, -1>(v12 * v15, v15, v14, v10, v9);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v18 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v16, v17);
  // pto: %pto1
  __gm__ float* v19 = PTOAS__GLOBAL_TENSOR_DATA(v18);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 2048> v20 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto1
  pto::Stride<2048, 2048, 2048, 2048, 1> v21 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v22 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v19, v20, v21);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v23;
  // pto: %pto2
  uint64_t v24 = (uint64_t) v8;
  TASSIGN(v23, v24);
  TLOAD(v23, v22);
  // pto: %pto3
  const int64_t v25 = 1;
  // pto: %pto3
  const int64_t v26 = 1;
  // pto: %pto3
  const int64_t v27 = 1;
  // pto: %pto3
  int64_t v28 = v9 * v10;
  // pto: %pto3
  int64_t v29 = v27 * v28;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v9, v10);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v10, v9);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v30, v31);
  // pto: %pto4
  __gm__ float* v33 = PTOAS__GLOBAL_TENSOR_DATA(v32);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 2048> v34 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto4
  pto::Stride<2048, 2048, 2048, 2048, 1> v35 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v36 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v33, v34, v35);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v37;
  // pto: %pto5
  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  TLOAD(v37, v36);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto6
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v39;
  // pto: %pto6
  uint64_t v40 = (uint64_t) v6;
  TASSIGN(v39, v40);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v39, v23, v37);
  // pto: %pto7
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v41;
  // pto: %pto7
  uint64_t v42 = (uint64_t) v5;
  TASSIGN(v41, v42);
  // pto: %pto8
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v43;
  // pto: %pto8
  uint64_t v44 = (uint64_t) v4;
  TASSIGN(v43, v44);
  TROWSUM(v43, v39, v41);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto9
  const int64_t v45 = 1;
  // pto: %pto9
  const int64_t v46 = 1;
  // pto: %pto9
  const int64_t v47 = 1;
  // pto: %pto9
  int64_t v48 = v9 * v9;
  // pto: %pto9
  int64_t v49 = v47 * v48;
  // pto: %pto9
  pto::Shape<1, 1, 1, -1, -1> v50 = pto::Shape<1, 1, 1, -1, -1>(v45, v46, v47, v9, v9);
  // pto: %pto9
  pto::Stride<-1, -1, -1, -1, -1> v51 = pto::Stride<-1, -1, -1, -1, -1>(v46 * v49, v49, v48, v9, v9);
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v52 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v50, v51);
  // pto: %pto10
  __gm__ float* v53 = PTOAS__GLOBAL_TENSOR_DATA(v52);
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 1> v54 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto10
  pto::Stride<1, 1, 1, 1, 1> v55 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN>(v53, v54, v55);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v56, v43);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}