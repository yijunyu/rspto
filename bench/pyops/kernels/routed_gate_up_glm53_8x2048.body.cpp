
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

static __aicore__ void glm53_routed_gate_up_2048(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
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
  // pto: %c8
  const int64_t v19 = 8;
  const int64_t v20 = 512;
  // pto: %c2048
  const int64_t v21 = 2048;
  // pto: %n_iters
  const int64_t v22 = 4;
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v23 = v17; v23 < v22; v23 += v18) {
    // pto: %n_off
    ;
    int64_t v24 = (int64_t) ((uint64_t) v23 * (uint64_t) v20);
    // pto: %pto0
    ;
    const int64_t v25 = 1;
    // pto: %pto0
    ;
    const int64_t v26 = 1;
    // pto: %pto0
    ;
    const int64_t v27 = 1;
    // pto: %pto0
    ;
    int64_t v28 = v19 * v21;
    // pto: %pto0
    ;
    int64_t v29 = v27 * v28;
    // pto: %pto0
    ;
    pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v19, v21);
    // pto: %pto0
    ;
    pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v21, v18);
    // pto: %pto0
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v30, v31);
    // pto: %pto1
    ;
    __gm__ float* v33 = PTOAS__GLOBAL_TENSOR_DATA(v32);
    // pto: %pto1
    ;
    const int64_t v34 = 0;
    // pto: %pto1
    ;
    pto::Shape<1, 1, 1, 8, 512> v35 = pto::Shape<1, 1, 1, 8, 512>();
    // pto: %pto1
    ;
    pto::Stride<16384, 16384, 16384, 2048, 1> v36 = pto::Stride<16384, 16384, 16384, 2048, 1>();
    // pto: %pto1
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND> v37 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND>(v33 + (v34 + v24), v35, v36);
    // pto: %pto2
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v38;
    // pto: %pto2
    ;
    uint64_t v39 = (uint64_t) v14;
    TASSIGN(v38, v39);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v38, v37);
    // pto: %pto3
    ;
    const int64_t v40 = 1;
    // pto: %pto3
    ;
    const int64_t v41 = 1;
    // pto: %pto3
    ;
    const int64_t v42 = 1;
    // pto: %pto3
    ;
    int64_t v43 = v19 * v21;
    // pto: %pto3
    ;
    int64_t v44 = v42 * v43;
    // pto: %pto3
    ;
    pto::Shape<1, 1, 1, -1, -1> v45 = pto::Shape<1, 1, 1, -1, -1>(v40, v41, v42, v19, v21);
    // pto: %pto3
    ;
    pto::Stride<-1, -1, -1, -1, -1> v46 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v44, v44, v43, v21, v18);
    // pto: %pto3
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v47 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v45, v46);
    // pto: %pto4
    ;
    __gm__ float* v48 = PTOAS__GLOBAL_TENSOR_DATA(v47);
    // pto: %pto4
    ;
    const int64_t v49 = 0;
    // pto: %pto4
    ;
    pto::Shape<1, 1, 1, 8, 512> v50 = pto::Shape<1, 1, 1, 8, 512>();
    // pto: %pto4
    ;
    pto::Stride<16384, 16384, 16384, 2048, 1> v51 = pto::Stride<16384, 16384, 16384, 2048, 1>();
    // pto: %pto4
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND> v52 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND>(v48 + (v49 + v24), v50, v51);
    // pto: %pto5
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v53;
    // pto: %pto5
    ;
    uint64_t v54 = (uint64_t) v13;
    TASSIGN(v53, v54);
    TLOAD(v53, v52);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto6
    ;
    const int64_t v55 = 1;
    // pto: %pto6
    ;
    const int64_t v56 = 1;
    // pto: %pto6
    ;
    const int64_t v57 = 1;
    // pto: %pto6
    ;
    int64_t v58 = v19 * v21;
    // pto: %pto6
    ;
    int64_t v59 = v57 * v58;
    // pto: %pto6
    ;
    pto::Shape<1, 1, 1, -1, -1> v60 = pto::Shape<1, 1, 1, -1, -1>(v55, v56, v57, v19, v21);
    // pto: %pto6
    ;
    pto::Stride<-1, -1, -1, -1, -1> v61 = pto::Stride<-1, -1, -1, -1, -1>(v56 * v59, v59, v58, v21, v18);
    // pto: %pto6
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v62 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v60, v61);
    // pto: %pto7
    ;
    __gm__ float* v63 = PTOAS__GLOBAL_TENSOR_DATA(v62);
    // pto: %pto7
    ;
    const int64_t v64 = 0;
    // pto: %pto7
    ;
    pto::Shape<1, 1, 1, 8, 512> v65 = pto::Shape<1, 1, 1, 8, 512>();
    // pto: %pto7
    ;
    pto::Stride<16384, 16384, 16384, 2048, 1> v66 = pto::Stride<16384, 16384, 16384, 2048, 1>();
    // pto: %pto7
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND> v67 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND>(v63 + (v64 + v24), v65, v66);
    // pto: %pto8
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
    // pto: %pto8
    ;
    uint64_t v69 = (uint64_t) v12;
    TASSIGN(v68, v69);
    TLOAD(v68, v67);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %pto9
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v70;
    // pto: %pto9
    ;
    uint64_t v71 = (uint64_t) v11;
    TASSIGN(v70, v71);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    TMUL(v70, v38, v53);
    // pto: %pto10
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72;
    // pto: %pto10
    ;
    uint64_t v73 = (uint64_t) v10;
    TASSIGN(v72, v73);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMUL(v72, v38, v68);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    // pto: %pto11
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
    // pto: %pto11
    ;
    uint64_t v75 = (uint64_t) v9;
    TASSIGN(v74, v75);
    pipe_barrier(PIPE_V);
    TMULS(v74, v70, v16);
    // pto: %pto13
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
    // pto: %pto13
    ;
    uint64_t v77 = (uint64_t) v8;
    TASSIGN(v76, v77);
    pipe_barrier(PIPE_V);
    TEXP(v76, v74);
    // pto: %pto14
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v78;
    // pto: %pto14
    ;
    uint64_t v79 = (uint64_t) v7;
    TASSIGN(v78, v79);
    pipe_barrier(PIPE_V);
    TADDS(v78, v76, v15);
    // pto: %pto16
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v80;
    // pto: %pto16
    ;
    uint64_t v81 = (uint64_t) v6;
    TASSIGN(v80, v81);
    pipe_barrier(PIPE_V);
    TDIV(v80, v70, v78);
    // pto: %pto17
    ;
    Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v82;
    // pto: %pto17
    ;
    uint64_t v83 = (uint64_t) v5;
    TASSIGN(v82, v83);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TMUL(v82, v80, v72);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto18
    ;
    const int64_t v84 = 1;
    // pto: %pto18
    ;
    const int64_t v85 = 1;
    // pto: %pto18
    ;
    const int64_t v86 = 1;
    // pto: %pto18
    ;
    int64_t v87 = v19 * v21;
    // pto: %pto18
    ;
    int64_t v88 = v86 * v87;
    // pto: %pto18
    ;
    pto::Shape<1, 1, 1, -1, -1> v89 = pto::Shape<1, 1, 1, -1, -1>(v84, v85, v86, v19, v21);
    // pto: %pto18
    ;
    pto::Stride<-1, -1, -1, -1, -1> v90 = pto::Stride<-1, -1, -1, -1, -1>(v85 * v88, v88, v87, v21, v18);
    // pto: %pto18
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v89, v90);
    // pto: %pto19
    ;
    __gm__ float* v92 = PTOAS__GLOBAL_TENSOR_DATA(v91);
    // pto: %pto19
    ;
    const int64_t v93 = 0;
    // pto: %pto19
    ;
    pto::Shape<1, 1, 1, 8, 512> v94 = pto::Shape<1, 1, 1, 8, 512>();
    // pto: %pto19
    ;
    pto::Stride<16384, 16384, 16384, 2048, 1> v95 = pto::Stride<16384, 16384, 16384, 2048, 1>();
    // pto: %pto19
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND> v96 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<16384, 16384, 16384, 2048, 1>, pto::Layout::ND>(v92 + (v93 + v24), v94, v95);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v96, v82);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}