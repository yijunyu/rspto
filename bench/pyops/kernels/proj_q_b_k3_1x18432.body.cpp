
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

static __aicore__ void k3_proj_q_b(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 147456;
  const int64_t v5 = 0;
  const int64_t v6 = 110592;
  const int64_t v7 = 73728;
  const int64_t v8 = 36864;
  // pto: %c1
  const int64_t v9 = 1;
  // pto: %c18432
  const int64_t v10 = 18432;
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
  const int64_t v19 = 1;
  // pto: %pto1
  const int64_t v20 = 1;
  // pto: %pto1
  const int64_t v21 = 1;
  // pto: %pto1
  int64_t v22 = v9 * v10;
  // pto: %pto1
  int64_t v23 = v21 * v22;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v24 = pto::Shape<1, 1, 1, -1, -1>(v19, v20, v21, v9, v10);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v25 = pto::Stride<-1, -1, -1, -1, -1>(v20 * v23, v23, v22, v10, v9);
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v26 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v24, v25);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 9216, BLayout::RowMajor, 1, 9216, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v27;
  // pto: %pto2
  uint64_t v28 = (uint64_t) v8;
  TASSIGN(v27, v28);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 9216, BLayout::RowMajor, 1, 9216, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v29;
  // pto: %pto3
  uint64_t v30 = (uint64_t) v7;
  TASSIGN(v29, v30);
  // pto: %pto4
  Tile<TileType::Vec, float, 1, 9216, BLayout::RowMajor, 1, 9216, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
  // pto: %pto4
  uint64_t v32 = (uint64_t) v6;
  TASSIGN(v31, v32);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 9216, BLayout::RowMajor, 1, 9216, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v33;
  // pto: %pto5
  uint64_t v34 = (uint64_t) v8;
  TASSIGN(v33, v34);
  // pto: %pto6
  Tile<TileType::Vec, float, 1, 9216, BLayout::RowMajor, 1, 9216, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v35;
  // pto: %pto6
  uint64_t v36 = (uint64_t) v5;
  TASSIGN(v35, v36);
  // pto: %pto7
  __gm__ float* v37 = PTOAS__GLOBAL_TENSOR_DATA(v18);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 9216> v38 = pto::Shape<1, 1, 1, 1, 9216>();
  // pto: %pto7
  pto::Stride<18432, 18432, 18432, 18432, 1> v39 = pto::Stride<18432, 18432, 18432, 18432, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND> v40 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND>(v37, v38, v39);
  TLOAD(v27, v40);
  // pto: %pto8
  __gm__ float* v41 = PTOAS__GLOBAL_TENSOR_DATA(v26);
  // pto: %pto8
  pto::Shape<1, 1, 1, 1, 9216> v42 = pto::Shape<1, 1, 1, 1, 9216>();
  // pto: %pto8
  pto::Stride<18432, 18432, 18432, 18432, 1> v43 = pto::Stride<18432, 18432, 18432, 18432, 1>();
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND>(v41, v42, v43);
  TLOAD(v29, v44);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v31, v27, v29);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto9
  __gm__ float* v45 = PTOAS__GLOBAL_TENSOR_DATA(v18);
  // pto: %pto9
  unsigned v46 = 9216;
  // pto: %pto9
  pto::Shape<1, 1, 1, 1, 9216> v47 = pto::Shape<1, 1, 1, 1, 9216>();
  // pto: %pto9
  pto::Stride<18432, 18432, 18432, 18432, 1> v48 = pto::Stride<18432, 18432, 18432, 18432, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND> v49 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND>(v45 + v46, v47, v48);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v27, v49);
  // pto: %pto10
  __gm__ float* v50 = PTOAS__GLOBAL_TENSOR_DATA(v26);
  // pto: %pto10
  unsigned v51 = 9216;
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 9216> v52 = pto::Shape<1, 1, 1, 1, 9216>();
  // pto: %pto10
  pto::Stride<18432, 18432, 18432, 18432, 1> v53 = pto::Stride<18432, 18432, 18432, 18432, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND> v54 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 9216>, pto::Stride<18432, 18432, 18432, 18432, 1>, pto::Layout::ND>(v50 + v51, v52, v53);
  TLOAD(v29, v54);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v33, v27, v29);
  TADD(v31, v31, v33);
  // pto: %pto11
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v55;
  // pto: %pto11
  uint64_t v56 = (uint64_t) v4;
  TASSIGN(v55, v56);
  TROWSUM(v55, v31, v35);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto12
  const int64_t v57 = 1;
  // pto: %pto12
  const int64_t v58 = 1;
  // pto: %pto12
  const int64_t v59 = 1;
  // pto: %pto12
  int64_t v60 = v9 * v9;
  // pto: %pto12
  int64_t v61 = v59 * v60;
  // pto: %pto12
  pto::Shape<1, 1, 1, -1, -1> v62 = pto::Shape<1, 1, 1, -1, -1>(v57, v58, v59, v9, v9);
  // pto: %pto12
  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v58 * v61, v61, v60, v9, v9);
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v62, v63);
  // pto: %pto13
  __gm__ float* v65 = PTOAS__GLOBAL_TENSOR_DATA(v64);
  // pto: %pto13
  pto::Shape<1, 1, 1, 1, 1> v66 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto13
  pto::Stride<1, 1, 1, 1, 1> v67 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto13
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN> v68 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN>(v65, v66, v67);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v68, v55);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}