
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

static __aicore__ void glm53_shexp_swiglu(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 73728;
  const int64_t v6 = 65536;
  const int64_t v7 = 57344;
  const int64_t v8 = 49152;
  const int64_t v9 = 40960;
  const int64_t v10 = 32768;
  const int64_t v11 = 24576;
  const int64_t v12 = 16384;
  const int64_t v13 = 8192;
  const int64_t v14 = 0;
  const float v15 = 1.0f;
  const float v16 = -1.0f;
  // pto: %c1
  const int64_t v17 = 1;
  // pto: %c2048
  const int64_t v18 = 2048;
  // pto: %pto0
  const int64_t v19 = 1;
  // pto: %pto0
  const int64_t v20 = 1;
  // pto: %pto0
  const int64_t v21 = 1;
  // pto: %pto0
  int64_t v22 = v17 * v18;
  // pto: %pto0
  int64_t v23 = v21 * v22;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v24 = pto::Shape<1, 1, 1, -1, -1>(v19, v20, v21, v17, v18);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v25 = pto::Stride<-1, -1, -1, -1, -1>(v20 * v23, v23, v22, v18, v17);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v26 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v24, v25);
  // pto: %pto1
  __gm__ float* v27 = PTOAS__GLOBAL_TENSOR_DATA(v26);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 2048> v28 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto1
  pto::Stride<2048, 2048, 2048, 2048, 1> v29 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v27, v28, v29);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
  // pto: %pto2
  uint64_t v32 = (uint64_t) v14;
  TASSIGN(v31, v32);
  TLOAD(v31, v30);
  // pto: %pto3
  const int64_t v33 = 1;
  // pto: %pto3
  const int64_t v34 = 1;
  // pto: %pto3
  const int64_t v35 = 1;
  // pto: %pto3
  int64_t v36 = v17 * v18;
  // pto: %pto3
  int64_t v37 = v35 * v36;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v17, v18);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v18, v17);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v38, v39);
  // pto: %pto4
  __gm__ float* v41 = PTOAS__GLOBAL_TENSOR_DATA(v40);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 2048> v42 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto4
  pto::Stride<2048, 2048, 2048, 2048, 1> v43 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v41, v42, v43);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
  // pto: %pto5
  uint64_t v46 = (uint64_t) v13;
  TASSIGN(v45, v46);
  TLOAD(v45, v44);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto6
  const int64_t v47 = 1;
  // pto: %pto6
  const int64_t v48 = 1;
  // pto: %pto6
  const int64_t v49 = 1;
  // pto: %pto6
  int64_t v50 = v17 * v18;
  // pto: %pto6
  int64_t v51 = v49 * v50;
  // pto: %pto6
  pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v17, v18);
  // pto: %pto6
  pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v18, v17);
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v52, v53);
  // pto: %pto7
  __gm__ float* v55 = PTOAS__GLOBAL_TENSOR_DATA(v54);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 2048> v56 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto7
  pto::Stride<2048, 2048, 2048, 2048, 1> v57 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v58 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v55, v56, v57);
  // pto: %pto8
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59;
  // pto: %pto8
  uint64_t v60 = (uint64_t) v12;
  TASSIGN(v59, v60);
  TLOAD(v59, v58);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v61;
  // pto: %pto9
  uint64_t v62 = (uint64_t) v11;
  TASSIGN(v61, v62);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v61, v31, v45);
  // pto: %pto10
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v63;
  // pto: %pto10
  uint64_t v64 = (uint64_t) v10;
  TASSIGN(v63, v64);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v63, v31, v59);
  // pto: %pto11
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v65;
  // pto: %pto11
  uint64_t v66 = (uint64_t) v9;
  TASSIGN(v65, v66);
  TMULS(v65, v61, v16);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
  // pto: %pto13
  uint64_t v68 = (uint64_t) v8;
  TASSIGN(v67, v68);
  TEXP(v67, v65);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69;
  // pto: %pto14
  uint64_t v70 = (uint64_t) v7;
  TASSIGN(v69, v70);
  TADDS(v69, v67, v15);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
  // pto: %pto16
  uint64_t v72 = (uint64_t) v6;
  TASSIGN(v71, v72);
  TDIV(v71, v61, v69);
  // pto: %pto17
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
  // pto: %pto17
  uint64_t v74 = (uint64_t) v5;
  TASSIGN(v73, v74);
  TMUL(v73, v71, v63);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto18
  const int64_t v75 = 1;
  // pto: %pto18
  const int64_t v76 = 1;
  // pto: %pto18
  const int64_t v77 = 1;
  // pto: %pto18
  int64_t v78 = v17 * v18;
  // pto: %pto18
  int64_t v79 = v77 * v78;
  // pto: %pto18
  pto::Shape<1, 1, 1, -1, -1> v80 = pto::Shape<1, 1, 1, -1, -1>(v75, v76, v77, v17, v18);
  // pto: %pto18
  pto::Stride<-1, -1, -1, -1, -1> v81 = pto::Stride<-1, -1, -1, -1, -1>(v76 * v79, v79, v78, v18, v17);
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v80, v81);
  // pto: %pto19
  __gm__ float* v83 = PTOAS__GLOBAL_TENSOR_DATA(v82);
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 2048> v84 = pto::Shape<1, 1, 1, 1, 2048>();
  // pto: %pto19
  pto::Stride<2048, 2048, 2048, 2048, 1> v85 = pto::Stride<2048, 2048, 2048, 2048, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND> v86 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<2048, 2048, 2048, 2048, 1>, pto::Layout::ND>(v83, v84, v85);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v86, v73);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}