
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

static __aicore__ void glm53_proj_q_a(__gm__ float* v1, __gm__ int8_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5) {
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
  // pto: %c1536
  const int64_t v18 = 1536;
  // pto: %c4096
  const int64_t v19 = 4096;
  // pto: %pto0
  const int64_t v20 = 1;
  // pto: %pto0
  const int64_t v21 = 1;
  // pto: %pto0
  const int64_t v22 = 1;
  // pto: %pto0
  int64_t v23 = v17 * v19;
  // pto: %pto0
  int64_t v24 = v22 * v23;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v17, v19);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v19, v17);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v25, v26);
  // pto: %pto1
  __gm__ float* v28 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 4096> v29 = pto::Shape<1, 1, 1, 1, 4096>();
  // pto: %pto1
  pto::Stride<4096, 4096, 4096, 4096, 1> v30 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v31 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v28, v29, v30);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v32;
  // pto: %pto2
  uint64_t v33 = (uint64_t) v16;
  TASSIGN(v32, v33);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TLOAD(v32, v31);
  // pto: %pto3
  const int64_t v34 = 1;
  // pto: %pto3
  const int64_t v35 = 1;
  // pto: %pto3
  const int64_t v36 = 1;
  // pto: %pto3
  int64_t v37 = v17 * v18;
  // pto: %pto3
  int64_t v38 = v36 * v37;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v39 = pto::Shape<1, 1, 1, -1, -1>(v34, v35, v36, v17, v18);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v40 = pto::Stride<-1, -1, -1, -1, -1>(v35 * v38, v38, v37, v18, v17);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v41 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v39, v40);
  // pto: %pto4
  const int64_t v42 = 1;
  // pto: %pto4
  const int64_t v43 = 1;
  // pto: %pto4
  const int64_t v44 = 1;
  // pto: %pto4
  int64_t v45 = v18 * v19;
  // pto: %pto4
  int64_t v46 = v44 * v45;
  // pto: %pto4
  pto::Shape<1, 1, 1, -1, -1> v47 = pto::Shape<1, 1, 1, -1, -1>(v42, v43, v44, v18, v19);
  // pto: %pto4
  pto::Stride<-1, -1, -1, -1, -1> v48 = pto::Stride<-1, -1, -1, -1, -1>(v43 * v46, v46, v45, v19, v17);
  // pto: %pto4
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v49 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v47, v48);
  // pto: %pto5
  const int64_t v50 = 1;
  // pto: %pto5
  const int64_t v51 = 1;
  // pto: %pto5
  const int64_t v52 = 1;
  // pto: %pto5
  int64_t v53 = v18 * v17;
  // pto: %pto5
  int64_t v54 = v52 * v53;
  // pto: %pto5
  pto::Shape<1, 1, 1, -1, -1> v55 = pto::Shape<1, 1, 1, -1, -1>(v50, v51, v52, v18, v17);
  // pto: %pto5
  pto::Stride<-1, -1, -1, -1, -1> v56 = pto::Stride<-1, -1, -1, -1, -1>(v51 * v54, v54, v53, v17, v17);
  // pto: %pto5
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v57 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v55, v56);
  // pto: %pto6
  const int64_t v58 = 1;
  // pto: %pto6
  const int64_t v59 = 1;
  // pto: %pto6
  const int64_t v60 = 1;
  // pto: %pto6
  int64_t v61 = v18 * v17;
  // pto: %pto6
  int64_t v62 = v60 * v61;
  // pto: %pto6
  pto::Shape<1, 1, 1, -1, -1> v63 = pto::Shape<1, 1, 1, -1, -1>(v58, v59, v60, v18, v17);
  // pto: %pto6
  pto::Stride<-1, -1, -1, -1, -1> v64 = pto::Stride<-1, -1, -1, -1, -1>(v59 * v62, v62, v61, v17, v17);
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v65 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v63, v64);
  // pto: %pto7
  Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66;
  // pto: %pto7
  uint64_t v67 = (uint64_t) v15;
  TASSIGN(v66, v67);
  // pto: %pto8
  Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
  // pto: %pto8
  uint64_t v69 = (uint64_t) v14;
  TASSIGN(v68, v69);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v70;
  // pto: %pto9
  uint64_t v71 = (uint64_t) v13;
  TASSIGN(v70, v71);
  // pto: %pto10
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72;
  // pto: %pto10
  uint64_t v73 = (uint64_t) v12;
  TASSIGN(v72, v73);
  // pto: %pto11
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
  // pto: %pto11
  uint64_t v75 = (uint64_t) v11;
  TASSIGN(v74, v75);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto12
  uint64_t v77 = (uint64_t) v10;
  TASSIGN(v76, v77);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v78;
  // pto: %pto13
  uint64_t v79 = (uint64_t) v9;
  TASSIGN(v78, v79);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v80;
  // pto: %pto14
  uint64_t v81 = (uint64_t) v8;
  TASSIGN(v80, v81);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v82;
  // pto: %pto15
  uint64_t v83 = (uint64_t) v7;
  TASSIGN(v82, v83);
  // pto: %pto16
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v84;
  // pto: %pto16
  uint64_t v85 = (uint64_t) v6;
  TASSIGN(v84, v85);
  // pto: %pto17
  int64_t v86 = get_block_idx();
  // pto: %pto19
  // pto: %pto18
  int64_t v87 = get_block_num();
  // pto: %pto20
  for (int64_t v88 = (int64_t) v86; v88 < v18; v88 += (int64_t) v87) {
    // pto: %pto21
    ;
    __gm__ int8_t* v89 = PTOAS__GLOBAL_TENSOR_DATA(v49);
    // pto: %pto21
    ;
    const int64_t v90 = 0;
    // pto: %pto21
    ;
    const int64_t v91 = 4096;
    // pto: %pto21
    ;
    pto::Shape<1, 1, 1, 1, 4096> v92 = pto::Shape<1, 1, 1, 1, 4096>();
    // pto: %pto21
    ;
    pto::Stride<4096, 4096, 4096, 4096, 1> v93 = pto::Stride<4096, 4096, 4096, 4096, 1>();
    // pto: %pto21
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v94 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v89 + (v90 + v88 * v91), v92, v93);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v66, v94);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RoundMode v95 = RoundMode::CAST_RINT;
    SaturationMode v96 = SaturationMode::ON;
    TCVT(v68, v66, v95, v96);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);
    RoundMode v97 = RoundMode::CAST_RINT;
    SaturationMode v98 = SaturationMode::ON;
    TCVT(v70, v68, v97, v98);
    pipe_barrier(PIPE_ALL);
    // pto: %pto22
    ;
    __gm__ float* v99 = PTOAS__GLOBAL_TENSOR_DATA(v65);
    // pto: %pto22
    ;
    const int64_t v100 = 0;
    // pto: %pto22
    ;
    pto::Shape<1, 1, 1, 1, 1> v101 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto22
    ;
    pto::Stride<1, 1, 1, 1, 1> v102 = pto::Stride<1, 1, 1, 1, 1>();
    // pto: %pto22
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v103 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v99 + (v100 + v88), v101, v102);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    TLOAD(v80, v103);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(v72, v70, v80);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    // pto: %pto23
    ;
    __gm__ float* v104 = PTOAS__GLOBAL_TENSOR_DATA(v57);
    // pto: %pto23
    ;
    const int64_t v105 = 0;
    // pto: %pto23
    ;
    pto::Shape<1, 1, 1, 1, 1> v106 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto23
    ;
    pto::Stride<1, 1, 1, 1, 1> v107 = pto::Stride<1, 1, 1, 1, 1>();
    // pto: %pto23
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v108 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v104 + (v105 + v88), v106, v107);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    TLOAD(v82, v108);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(v74, v72, v82);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    pipe_barrier(PIPE_V);
    TMUL(v76, v74, v32);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TROWSUM(v84, v76, v78);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_ALL);
    // pto: %pto24
    ;
    __gm__ float* v109 = PTOAS__GLOBAL_TENSOR_DATA(v41);
    // pto: %pto24
    ;
    const int64_t v110 = 0;
    // pto: %pto24
    ;
    pto::Shape<1, 1, 1, 1, 1> v111 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto24
    ;
    pto::Stride<1536, 1536, 1536, 1536, 1> v112 = pto::Stride<1536, 1536, 1536, 1536, 1>();
    // pto: %pto24
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1536, 1536, 1536, 1536, 1>, pto::Layout::ND> v113 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1536, 1536, 1536, 1536, 1>, pto::Layout::ND>(v109 + (v110 + v88), v111, v112);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v113, v84);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}