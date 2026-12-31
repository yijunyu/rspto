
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

static __aicore__ void bm_rmsnorm_8_1280(__gm__ float* v1, __gm__ float* v2) {
  using T = float;
  const int64_t v3 = 103680;
  const int64_t v4 = 103424;
  const int64_t v5 = 103168;
  const int64_t v6 = 102912;
  const int64_t v7 = 102656;
  const int64_t v8 = 102400;
  const int64_t v9 = 40960;
  const int64_t v10 = 61440;
  const int64_t v11 = 0;
  const float v12 = 9.99999997E-7f;
  const float v13 = 7.81250012E-4f;
  // pto: %c1
  const int64_t v14 = 1;
  // pto: %c8
  const int64_t v15 = 8;
  // pto: %c1280
  const int64_t v16 = 1280;
  // pto: %pto0
  const int64_t v17 = 1;
  // pto: %pto0
  const int64_t v18 = 1;
  // pto: %pto0
  const int64_t v19 = 1;
  // pto: %pto0
  int64_t v20 = v15 * v16;
  // pto: %pto0
  int64_t v21 = v19 * v20;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v22 = pto::Shape<1, 1, 1, -1, -1>(v17, v18, v19, v15, v16);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v23 = pto::Stride<-1, -1, -1, -1, -1>(v18 * v21, v21, v20, v16, v14);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v24 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v22, v23);
  // pto: %pto1
  __gm__ float* v25 = PTOAS__GLOBAL_TENSOR_DATA(v24);
  // pto: %pto1
  pto::Shape<1, 1, 1, 8, 1280> v26 = pto::Shape<1, 1, 1, 8, 1280>();
  // pto: %pto1
  pto::Stride<10240, 10240, 10240, 1280, 1> v27 = pto::Stride<10240, 10240, 10240, 1280, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<10240, 10240, 10240, 1280, 1>, pto::Layout::ND> v28 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<10240, 10240, 10240, 1280, 1>, pto::Layout::ND>(v25, v26, v27);
  // pto: %pto2
  Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v29;
  // pto: %pto2
  uint64_t v30 = (uint64_t) v11;
  TASSIGN(v29, v30);
  TLOAD(v29, v28);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto5
  Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
  // pto: %pto5
  uint64_t v32 = (uint64_t) v10;
  TASSIGN(v31, v32);
  // pto: %pto6
  Tile<TileType::Vec, float, 8, 640, BLayout::RowMajor, 8, 640, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v33;
  // pto: %pto6
  uint64_t v34 = (uint64_t) v9;
  TASSIGN(v33, v34);
  // pto: %pto7
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v35;
  // pto: %pto7
  uint64_t v36 = (uint64_t) v8;
  TASSIGN(v35, v36);
  // pto: %pto8
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v37;
  // pto: %pto8
  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  // pto: %pto9
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v39;
  // pto: %pto9
  uint64_t v40 = (uint64_t) v6;
  TASSIGN(v39, v40);
  // pto: %pto10
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v41;
  // pto: %pto10
  uint64_t v42 = (uint64_t) v5;
  TASSIGN(v41, v42);
  // pto: %pto11
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v43;
  // pto: %pto11
  uint64_t v44 = (uint64_t) v4;
  TASSIGN(v43, v44);
  // pto: %pto12
  Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
  // pto: %pto12
  uint64_t v46 = (uint64_t) v3;
  TASSIGN(v45, v46);
  // pto: %pto13
  Tile<TileType::Vec, float, 8, 1280, BLayout::RowMajor, 8, 1280, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v47;
  // pto: %pto13
  uint64_t v48 = (uint64_t) v11;
  TASSIGN(v47, v48);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v31, v29, v29);
  pipe_barrier(PIPE_ALL);
  TROWSUM(v35, v31, v33);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TMULS(v37, v35, v13);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TADDS(v39, v37, v12);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TSQRT(v41, v39);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TRECIP(v43, v41);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TROWEXPAND(v45, v43);
  pipe_barrier(PIPE_ALL);
  TMUL(v47, v29, v45);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  // pto: %pto14
  const int64_t v49 = 1;
  // pto: %pto14
  const int64_t v50 = 1;
  // pto: %pto14
  const int64_t v51 = 1;
  // pto: %pto14
  int64_t v52 = v15 * v16;
  // pto: %pto14
  int64_t v53 = v51 * v52;
  // pto: %pto14
  pto::Shape<1, 1, 1, -1, -1> v54 = pto::Shape<1, 1, 1, -1, -1>(v49, v50, v51, v15, v16);
  // pto: %pto14
  pto::Stride<-1, -1, -1, -1, -1> v55 = pto::Stride<-1, -1, -1, -1, -1>(v50 * v53, v53, v52, v16, v14);
  // pto: %pto14
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v54, v55);
  // pto: %pto15
  __gm__ float* v57 = PTOAS__GLOBAL_TENSOR_DATA(v56);
  // pto: %pto15
  pto::Shape<1, 1, 1, 8, 1280> v58 = pto::Shape<1, 1, 1, 8, 1280>();
  // pto: %pto15
  pto::Stride<10240, 10240, 10240, 1280, 1> v59 = pto::Stride<10240, 10240, 10240, 1280, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<10240, 10240, 10240, 1280, 1>, pto::Layout::ND> v60 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1280>, pto::Stride<10240, 10240, 10240, 1280, 1>, pto::Layout::ND>(v57, v58, v59);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v60, v47);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}