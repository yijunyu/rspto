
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

static __aicore__ void glm53_dense_swiglu(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 147456;
  const int64_t v6 = 131072;
  const int64_t v7 = 114688;
  const int64_t v8 = 98304;
  const int64_t v9 = 81920;
  const int64_t v10 = 65536;
  const int64_t v11 = 49152;
  const int64_t v12 = 32768;
  const int64_t v13 = 16384;
  const int64_t v14 = 0;
  const float v15 = 1.0f;
  const float v16 = -1.0f;
  const int64_t v17 = 0;
  const int64_t v18 = 1;
  const int64_t v19 = 4096;
  // pto: %c12288
  const int64_t v20 = 12288;
  // pto: %n_iters
  const int64_t v21 = 3;
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v22 = v17; v22 < v21; v22 += v18) {
    // pto: %n_off
    ;
    int64_t v23 = (int64_t) ((uint64_t) v22 * (uint64_t) v19);
    // pto: %pto0
    ;
    const int64_t v24 = 1;
    // pto: %pto0
    ;
    const int64_t v25 = 1;
    // pto: %pto0
    ;
    const int64_t v26 = 1;
    // pto: %pto0
    ;
    int64_t v27 = v18 * v20;
    // pto: %pto0
    ;
    int64_t v28 = v26 * v27;
    // pto: %pto0
    ;
    pto::Shape<1, 1, 1, -1, -1> v29 = pto::Shape<1, 1, 1, -1, -1>(v24, v25, v26, v18, v20);
    // pto: %pto0
    ;
    pto::Stride<-1, -1, -1, -1, -1> v30 = pto::Stride<-1, -1, -1, -1, -1>(v25 * v28, v28, v27, v20, v18);
    // pto: %pto0
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v31 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v29, v30);
    // pto: %pto1
    ;
    __gm__ float* v32 = PTOAS__GLOBAL_TENSOR_DATA(v31);
    // pto: %pto1
    ;
    const int64_t v33 = 0;
    // pto: %pto1
    ;
    pto::Shape<1, 1, 1, 1, 4096> v34 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto1
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v35 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %pto1
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v36 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v32 + (v33 + v23), v34, v35);
    // pto: %pto2
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v37;
    // pto: %pto2
    ;
    uint64_t v38 = (uint64_t) v14;
    TASSIGN(v37, v38);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v37, v36);
    // pto: %pto3
    ;
    const int64_t v39 = 1;
    // pto: %pto3
    ;
    const int64_t v40 = 1;
    // pto: %pto3
    ;
    const int64_t v41 = 1;
    // pto: %pto3
    ;
    int64_t v42 = v18 * v20;
    // pto: %pto3
    ;
    int64_t v43 = v41 * v42;
    // pto: %pto3
    ;
    pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v18, v20);
    // pto: %pto3
    ;
    pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v20, v18);
    // pto: %pto3
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v44, v45);
    // pto: %pto4
    ;
    __gm__ float* v47 = PTOAS__GLOBAL_TENSOR_DATA(v46);
    // pto: %pto4
    ;
    const int64_t v48 = 0;
    // pto: %pto4
    ;
    pto::Shape<1, 1, 1, 1, 4096> v49 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto4
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v50 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %pto4
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v47 + (v48 + v23), v49, v50);
    // pto: %pto5
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v52;
    // pto: %pto5
    ;
    uint64_t v53 = (uint64_t) v13;
    TASSIGN(v52, v53);
    TLOAD(v52, v51);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto6
    ;
    const int64_t v54 = 1;
    // pto: %pto6
    ;
    const int64_t v55 = 1;
    // pto: %pto6
    ;
    const int64_t v56 = 1;
    // pto: %pto6
    ;
    int64_t v57 = v18 * v20;
    // pto: %pto6
    ;
    int64_t v58 = v56 * v57;
    // pto: %pto6
    ;
    pto::Shape<1, 1, 1, -1, -1> v59 = pto::Shape<1, 1, 1, -1, -1>(v54, v55, v56, v18, v20);
    // pto: %pto6
    ;
    pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v55 * v58, v58, v57, v20, v18);
    // pto: %pto6
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v59, v60);
    // pto: %pto7
    ;
    __gm__ float* v62 = PTOAS__GLOBAL_TENSOR_DATA(v61);
    // pto: %pto7
    ;
    const int64_t v63 = 0;
    // pto: %pto7
    ;
    pto::Shape<1, 1, 1, 1, 4096> v64 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto7
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v65 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %pto7
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v66 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v62 + (v63 + v23), v64, v65);
    // pto: %pto8
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
    // pto: %pto8
    ;
    uint64_t v68 = (uint64_t) v12;
    TASSIGN(v67, v68);
    TLOAD(v67, v66);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %pto9
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69;
    // pto: %pto9
    ;
    uint64_t v70 = (uint64_t) v11;
    TASSIGN(v69, v70);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    TMUL(v69, v37, v52);
    // pto: %pto10
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
    // pto: %pto10
    ;
    uint64_t v72 = (uint64_t) v10;
    TASSIGN(v71, v72);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMUL(v71, v37, v67);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    // pto: %pto11
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
    // pto: %pto11
    ;
    uint64_t v74 = (uint64_t) v9;
    TASSIGN(v73, v74);
    pipe_barrier(PIPE_V);
    TMULS(v73, v69, v16);
    // pto: %pto13
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
    // pto: %pto13
    ;
    uint64_t v76 = (uint64_t) v8;
    TASSIGN(v75, v76);
    pipe_barrier(PIPE_V);
    TEXP(v75, v73);
    // pto: %pto14
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77;
    // pto: %pto14
    ;
    uint64_t v78 = (uint64_t) v7;
    TASSIGN(v77, v78);
    pipe_barrier(PIPE_V);
    TADDS(v77, v75, v15);
    // pto: %pto16
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79;
    // pto: %pto16
    ;
    uint64_t v80 = (uint64_t) v6;
    TASSIGN(v79, v80);
    pipe_barrier(PIPE_V);
    TDIV(v79, v69, v77);
    // pto: %pto17
    ;
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v81;
    // pto: %pto17
    ;
    uint64_t v82 = (uint64_t) v5;
    TASSIGN(v81, v82);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TMUL(v81, v79, v71);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto18
    ;
    const int64_t v83 = 1;
    // pto: %pto18
    ;
    const int64_t v84 = 1;
    // pto: %pto18
    ;
    const int64_t v85 = 1;
    // pto: %pto18
    ;
    int64_t v86 = v18 * v20;
    // pto: %pto18
    ;
    int64_t v87 = v85 * v86;
    // pto: %pto18
    ;
    pto::Shape<1, 1, 1, -1, -1> v88 = pto::Shape<1, 1, 1, -1, -1>(v83, v84, v85, v18, v20);
    // pto: %pto18
    ;
    pto::Stride<-1, -1, -1, -1, -1> v89 = pto::Stride<-1, -1, -1, -1, -1>(v84 * v87, v87, v86, v20, v18);
    // pto: %pto18
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v90 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v88, v89);
    // pto: %pto19
    ;
    __gm__ float* v91 = PTOAS__GLOBAL_TENSOR_DATA(v90);
    // pto: %pto19
    ;
    const int64_t v92 = 0;
    // pto: %pto19
    ;
    pto::Shape<1, 1, 1, 1, 4096> v93 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto19
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v94 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %pto19
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v95 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v91 + (v92 + v23), v93, v94);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v95, v81);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}