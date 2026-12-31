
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

static __aicore__ void glm53_proj_shexp_down(__gm__ float* v1, __gm__ int8_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5) {
  using T = float;
  const int64_t v6 = 111104;
  const int64_t v7 = 78080;
  const int64_t v8 = 61440;
  const int64_t v9 = 16384;
  const int64_t v10 = 94720;
  const int64_t v11 = 78336;
  const int64_t v12 = 61696;
  const int64_t v13 = 45056;
  const int64_t v14 = 36864;
  const int64_t v15 = 32768;
  const int64_t v16 = 0;
  // pto: %c1
  const int64_t v17 = 1;
  // pto: %c4096
  const int64_t v18 = 4096;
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
  pto::Shape<1, 1, 1, 1, 4096> v28 = pto::Shape<1, 1, 1, 1, 4096>();
  // pto: %pto1
  pto::Stride<4096, 4096, 4096, 4096, 1> v29 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v27, v28, v29);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
  // pto: %pto2
  uint64_t v32 = (uint64_t) v16;
  TASSIGN(v31, v32);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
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
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v38, v39);
  // pto: %pto4
  const int64_t v41 = 1;
  // pto: %pto4
  const int64_t v42 = 1;
  // pto: %pto4
  const int64_t v43 = 1;
  // pto: %pto4
  int64_t v44 = v18 * v18;
  // pto: %pto4
  int64_t v45 = v43 * v44;
  // pto: %pto4
  pto::Shape<1, 1, 1, -1, -1> v46 = pto::Shape<1, 1, 1, -1, -1>(v41, v42, v43, v18, v18);
  // pto: %pto4
  pto::Stride<-1, -1, -1, -1, -1> v47 = pto::Stride<-1, -1, -1, -1, -1>(v42 * v45, v45, v44, v18, v17);
  // pto: %pto4
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v48 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v46, v47);
  // pto: %pto5
  const int64_t v49 = 1;
  // pto: %pto5
  const int64_t v50 = 1;
  // pto: %pto5
  const int64_t v51 = 1;
  // pto: %pto5
  int64_t v52 = v18 * v17;
  // pto: %pto5
  int64_t v53 = v51 * v52;
  // pto: %pto5
  pto::Shape<1, 1, 1, -1, -1> v54 = pto::Shape<1, 1, 1, -1, -1>(v49, v50, v51, v18, v17);
  // pto: %pto5
  pto::Stride<-1, -1, -1, -1, -1> v55 = pto::Stride<-1, -1, -1, -1, -1>(v50 * v53, v53, v52, v17, v17);
  // pto: %pto5
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v54, v55);
  // pto: %pto6
  const int64_t v57 = 1;
  // pto: %pto6
  const int64_t v58 = 1;
  // pto: %pto6
  const int64_t v59 = 1;
  // pto: %pto6
  int64_t v60 = v18 * v17;
  // pto: %pto6
  int64_t v61 = v59 * v60;
  // pto: %pto6
  pto::Shape<1, 1, 1, -1, -1> v62 = pto::Shape<1, 1, 1, -1, -1>(v57, v58, v59, v18, v17);
  // pto: %pto6
  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v58 * v61, v61, v60, v17, v17);
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v62, v63);
  // pto: %pto7
  Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v65;
  // pto: %pto7
  uint64_t v66 = (uint64_t) v15;
  TASSIGN(v65, v66);
  // pto: %pto8
  Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
  // pto: %pto8
  uint64_t v68 = (uint64_t) v14;
  TASSIGN(v67, v68);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69;
  // pto: %pto9
  uint64_t v70 = (uint64_t) v13;
  TASSIGN(v69, v70);
  // pto: %pto10
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
  // pto: %pto10
  uint64_t v72 = (uint64_t) v12;
  TASSIGN(v71, v72);
  // pto: %pto11
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
  // pto: %pto11
  uint64_t v74 = (uint64_t) v11;
  TASSIGN(v73, v74);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
  // pto: %pto12
  uint64_t v76 = (uint64_t) v10;
  TASSIGN(v75, v76);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77;
  // pto: %pto13
  uint64_t v78 = (uint64_t) v9;
  TASSIGN(v77, v78);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79;
  // pto: %pto14
  uint64_t v80 = (uint64_t) v8;
  TASSIGN(v79, v80);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v81;
  // pto: %pto15
  uint64_t v82 = (uint64_t) v7;
  TASSIGN(v81, v82);
  // pto: %pto16
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v83;
  // pto: %pto16
  uint64_t v84 = (uint64_t) v6;
  TASSIGN(v83, v84);
  // pto: %pto17
  int64_t v85 = get_block_idx();
  // pto: %pto19
  // pto: %pto18
  int64_t v86 = get_block_num();
  // pto: %pto20
  for (int64_t v87 = (int64_t) v85; v87 < v18; v87 += (int64_t) v86) {
    // pto: %pto21
    ;
    __gm__ int8_t* v88 = PTOAS__GLOBAL_TENSOR_DATA(v48);
    // pto: %pto21
    ;
    const int64_t v89 = 0;
    // pto: %pto21
    ;
    const int64_t v90 = 4096;
    // pto: %pto21
    ;
    pto::Shape<1, 1, 1, 1, 4096> v91 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto21
    ;
    pto::Stride<4096, 4096, 4096, 4096, 1> v92 = pto::Stride<4096, 4096, 4096, 4096, 1>();
    // pto: %pto21
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v93 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v88 + (v89 + v87 * v90), v91, v92);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v65, v93);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RoundMode v94 = RoundMode::CAST_RINT;
    SaturationMode v95 = SaturationMode::ON;
    TCVT(v67, v65, v94, v95);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RoundMode v96 = RoundMode::CAST_RINT;
    SaturationMode v97 = SaturationMode::ON;
    TCVT(v69, v67, v96, v97);
    pipe_barrier(PIPE_ALL);
    // pto: %pto22
    ;
    __gm__ float* v98 = PTOAS__GLOBAL_TENSOR_DATA(v64);
    // pto: %pto22
    ;
    const int64_t v99 = 0;
    // pto: %pto22
    ;
    pto::Shape<1, 1, 1, 1, 1> v100 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto22
    ;
    pto::Stride<1, 1, 1, 1, 1> v101 = pto::Stride<1, 1, 1, 1, 1>();
    // pto: %pto22
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v102 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v98 + (v99 + v87), v100, v101);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    TLOAD(v79, v102);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(v71, v69, v79);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    // pto: %pto23
    ;
    __gm__ float* v103 = PTOAS__GLOBAL_TENSOR_DATA(v56);
    // pto: %pto23
    ;
    const int64_t v104 = 0;
    // pto: %pto23
    ;
    pto::Shape<1, 1, 1, 1, 1> v105 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto23
    ;
    pto::Stride<1, 1, 1, 1, 1> v106 = pto::Stride<1, 1, 1, 1, 1>();
    // pto: %pto23
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v107 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v103 + (v104 + v87), v105, v106);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    TLOAD(v81, v107);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(v73, v71, v81);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    pipe_barrier(PIPE_V);
    TMUL(v75, v73, v31);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TROWSUM(v83, v75, v77);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_ALL);
    // pto: %pto24
    ;
    __gm__ float* v108 = PTOAS__GLOBAL_TENSOR_DATA(v40);
    // pto: %pto24
    ;
    const int64_t v109 = 0;
    // pto: %pto24
    ;
    pto::Shape<1, 1, 1, 1, 1> v110 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto24
    ;
    pto::Stride<4096, 4096, 4096, 4096, 1> v111 = pto::Stride<4096, 4096, 4096, 4096, 1>();
    // pto: %pto24
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v112 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v108 + (v109 + v87), v110, v111);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v112, v83);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}