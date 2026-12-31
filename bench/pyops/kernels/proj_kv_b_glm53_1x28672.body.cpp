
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

static __aicore__ void glm53_proj_kv_b(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 143360;
  const int64_t v5 = 0;
  const int64_t v6 = 114688;
  const int64_t v7 = 86016;
  const int64_t v8 = 57344;
  const int64_t v9 = 28672;
  // pto: %c1
  const int64_t v10 = 1;
  // pto: %c28672
  const int64_t v11 = 28672;
  // pto: %pto0
  const int64_t v12 = 1;
  // pto: %pto0
  const int64_t v13 = 1;
  // pto: %pto0
  const int64_t v14 = 1;
  // pto: %pto0
  int64_t v15 = v10 * v11;
  // pto: %pto0
  int64_t v16 = v14 * v15;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v17 = pto::Shape<1, 1, 1, -1, -1>(v12, v13, v14, v10, v11);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v18 = pto::Stride<-1, -1, -1, -1, -1>(v13 * v16, v16, v15, v11, v10);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v19 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v17, v18);
  // pto: %pto1
  const int64_t v20 = 1;
  // pto: %pto1
  const int64_t v21 = 1;
  // pto: %pto1
  const int64_t v22 = 1;
  // pto: %pto1
  int64_t v23 = v10 * v11;
  // pto: %pto1
  int64_t v24 = v22 * v23;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v10, v11);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v11, v10);
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v25, v26);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v28;
  // pto: %pto2
  uint64_t v29 = (uint64_t) v9;
  TASSIGN(v28, v29);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v30;
  // pto: %pto3
  uint64_t v31 = (uint64_t) v8;
  TASSIGN(v30, v31);
  // pto: %pto4
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v32;
  // pto: %pto4
  uint64_t v33 = (uint64_t) v7;
  TASSIGN(v32, v33);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v34;
  // pto: %pto5
  uint64_t v35 = (uint64_t) v6;
  TASSIGN(v34, v35);
  // pto: %pto6
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v36;
  // pto: %pto6
  uint64_t v37 = (uint64_t) v5;
  TASSIGN(v36, v37);
  // pto: %pto7
  __gm__ float* v38 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 7168> v39 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto7
  pto::Stride<28672, 28672, 28672, 28672, 1> v40 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v41 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v38, v39, v40);
  TLOAD(v28, v41);
  // pto: %pto8
  __gm__ float* v42 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto8
  pto::Shape<1, 1, 1, 1, 7168> v43 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto8
  pto::Stride<28672, 28672, 28672, 28672, 1> v44 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v45 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v42, v43, v44);
  TLOAD(v30, v45);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v32, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto9
  __gm__ float* v46 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto9
  unsigned v47 = 7168;
  // pto: %pto9
  pto::Shape<1, 1, 1, 1, 7168> v48 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto9
  pto::Stride<28672, 28672, 28672, 28672, 1> v49 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v50 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v46 + v47, v48, v49);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v50);
  // pto: %pto10
  __gm__ float* v51 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto10
  unsigned v52 = 7168;
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 7168> v53 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto10
  pto::Stride<28672, 28672, 28672, 28672, 1> v54 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v55 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v51 + v52, v53, v54);
  TLOAD(v30, v55);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TADD(v32, v32, v34);
  // pto: %pto11
  __gm__ float* v56 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto11
  unsigned v57 = 14336;
  // pto: %pto11
  pto::Shape<1, 1, 1, 1, 7168> v58 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto11
  pto::Stride<28672, 28672, 28672, 28672, 1> v59 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v60 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v56 + v57, v58, v59);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v28, v60);
  // pto: %pto12
  __gm__ float* v61 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto12
  unsigned v62 = 14336;
  // pto: %pto12
  pto::Shape<1, 1, 1, 1, 7168> v63 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto12
  pto::Stride<28672, 28672, 28672, 28672, 1> v64 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v65 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v61 + v62, v63, v64);
  TLOAD(v30, v65);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TADD(v32, v32, v34);
  // pto: %pto13
  __gm__ float* v66 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto13
  unsigned v67 = 21504;
  // pto: %pto13
  pto::Shape<1, 1, 1, 1, 7168> v68 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto13
  pto::Stride<28672, 28672, 28672, 28672, 1> v69 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto13
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v70 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v66 + v67, v68, v69);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v28, v70);
  // pto: %pto14
  __gm__ float* v71 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto14
  unsigned v72 = 21504;
  // pto: %pto14
  pto::Shape<1, 1, 1, 1, 7168> v73 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto14
  pto::Stride<28672, 28672, 28672, 28672, 1> v74 = pto::Stride<28672, 28672, 28672, 28672, 1>();
  // pto: %pto14
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND> v75 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<28672, 28672, 28672, 28672, 1>, pto::Layout::ND>(v71 + v72, v73, v74);
  TLOAD(v30, v75);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  TADD(v32, v32, v34);
  // pto: %pto15
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto15
  uint64_t v77 = (uint64_t) v4;
  TASSIGN(v76, v77);
  TROWSUM(v76, v32, v36);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto16
  const int64_t v78 = 1;
  // pto: %pto16
  const int64_t v79 = 1;
  // pto: %pto16
  const int64_t v80 = 1;
  // pto: %pto16
  int64_t v81 = v10 * v10;
  // pto: %pto16
  int64_t v82 = v80 * v81;
  // pto: %pto16
  pto::Shape<1, 1, 1, -1, -1> v83 = pto::Shape<1, 1, 1, -1, -1>(v78, v79, v80, v10, v10);
  // pto: %pto16
  pto::Stride<-1, -1, -1, -1, -1> v84 = pto::Stride<-1, -1, -1, -1, -1>(v79 * v82, v82, v81, v10, v10);
  // pto: %pto16
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v83, v84);
  // pto: %pto17
  __gm__ float* v86 = PTOAS__GLOBAL_TENSOR_DATA(v85);
  // pto: %pto17
  pto::Shape<1, 1, 1, 1, 1> v87 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto17
  pto::Stride<1, 1, 1, 1, 1> v88 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto17
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN> v89 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN>(v86, v87, v88);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v89, v76);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}