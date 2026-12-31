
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

static __aicore__ void k3_rope_64(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 2304;
  const int64_t v6 = 2048;
  const int64_t v7 = 1792;
  const int64_t v8 = 1536;
  const int64_t v9 = 1280;
  const int64_t v10 = 1024;
  const int64_t v11 = 768;
  const int64_t v12 = 512;
  const int64_t v13 = 256;
  const int64_t v14 = 0;
  // pto: %c1
  const int64_t v15 = 1;
  // pto: %c2
  const int64_t v16 = 2;
  // pto: %c32
  const int64_t v17 = 32;
  // pto: %pto0
  const int64_t v18 = 1;
  // pto: %pto0
  const int64_t v19 = 1;
  // pto: %pto0
  const int64_t v20 = 1;
  // pto: %pto0
  int64_t v21 = v15 * v17;
  // pto: %pto0
  int64_t v22 = v20 * v21;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v23 = pto::Shape<1, 1, 1, -1, -1>(v18, v19, v20, v15, v17);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v24 = pto::Stride<-1, -1, -1, -1, -1>(v19 * v22, v22, v21, v17, v15);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v25 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v23, v24);
  // pto: %pto1
  __gm__ float* v26 = PTOAS__GLOBAL_TENSOR_DATA(v25);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 32> v27 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto1
  pto::Stride<32, 32, 32, 32, 1> v28 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v29 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v26, v27, v28);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v30;
  // pto: %pto2
  uint64_t v31 = (uint64_t) v14;
  TASSIGN(v30, v31);
  TLOAD(v30, v29);
  // pto: %pto3
  const int64_t v32 = 1;
  // pto: %pto3
  const int64_t v33 = 1;
  // pto: %pto3
  const int64_t v34 = 1;
  // pto: %pto3
  int64_t v35 = v16 * v17;
  // pto: %pto3
  int64_t v36 = v34 * v35;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v37 = pto::Shape<1, 1, 1, -1, -1>(v32, v33, v34, v16, v17);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v38 = pto::Stride<-1, -1, -1, -1, -1>(v33 * v36, v36, v35, v17, v15);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v39 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v37, v38);
  // pto: %pto4
  __gm__ float* v40 = PTOAS__GLOBAL_TENSOR_DATA(v39);
  // pto: %pto4
  unsigned v41 = 32;
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 32> v42 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto4
  pto::Stride<32, 32, 32, 32, 1> v43 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v40 + v41, v42, v43);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
  // pto: %pto5
  uint64_t v46 = (uint64_t) v13;
  TASSIGN(v45, v46);
  TLOAD(v45, v44);
  // pto: %pto6
  const int64_t v47 = 1;
  // pto: %pto6
  const int64_t v48 = 1;
  // pto: %pto6
  const int64_t v49 = 1;
  // pto: %pto6
  int64_t v50 = v15 * v17;
  // pto: %pto6
  int64_t v51 = v49 * v50;
  // pto: %pto6
  pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v15, v17);
  // pto: %pto6
  pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v17, v15);
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v52, v53);
  // pto: %pto7
  __gm__ float* v55 = PTOAS__GLOBAL_TENSOR_DATA(v54);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 32> v56 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto7
  pto::Stride<32, 32, 32, 32, 1> v57 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v58 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v55, v56, v57);
  // pto: %pto8
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59;
  // pto: %pto8
  uint64_t v60 = (uint64_t) v12;
  TASSIGN(v59, v60);
  TLOAD(v59, v58);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto9
  const int64_t v61 = 1;
  // pto: %pto9
  const int64_t v62 = 1;
  // pto: %pto9
  const int64_t v63 = 1;
  // pto: %pto9
  int64_t v64 = v15 * v17;
  // pto: %pto9
  int64_t v65 = v63 * v64;
  // pto: %pto9
  pto::Shape<1, 1, 1, -1, -1> v66 = pto::Shape<1, 1, 1, -1, -1>(v61, v62, v63, v15, v17);
  // pto: %pto9
  pto::Stride<-1, -1, -1, -1, -1> v67 = pto::Stride<-1, -1, -1, -1, -1>(v62 * v65, v65, v64, v17, v15);
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v68 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v66, v67);
  // pto: %pto10
  __gm__ float* v69 = PTOAS__GLOBAL_TENSOR_DATA(v68);
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 32> v70 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto10
  pto::Stride<32, 32, 32, 32, 1> v71 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v72 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v69, v70, v71);
  // pto: %pto11
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
  // pto: %pto11
  uint64_t v74 = (uint64_t) v11;
  TASSIGN(v73, v74);
  TLOAD(v73, v72);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
  // pto: %pto12
  uint64_t v76 = (uint64_t) v10;
  TASSIGN(v75, v76);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v75, v30, v59);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77;
  // pto: %pto13
  uint64_t v78 = (uint64_t) v9;
  TASSIGN(v77, v78);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v77, v45, v73);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79;
  // pto: %pto14
  uint64_t v80 = (uint64_t) v8;
  TASSIGN(v79, v80);
  pipe_barrier(PIPE_V);
  TSUB(v79, v75, v77);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v81;
  // pto: %pto15
  uint64_t v82 = (uint64_t) v7;
  TASSIGN(v81, v82);
  TMUL(v81, v45, v59);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v83;
  // pto: %pto16
  uint64_t v84 = (uint64_t) v6;
  TASSIGN(v83, v84);
  TMUL(v83, v30, v73);
  // pto: %pto17
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v85;
  // pto: %pto17
  uint64_t v86 = (uint64_t) v5;
  TASSIGN(v85, v86);
  pipe_barrier(PIPE_V);
  TADD(v85, v81, v83);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  // pto: %pto18
  const int64_t v87 = 1;
  // pto: %pto18
  const int64_t v88 = 1;
  // pto: %pto18
  const int64_t v89 = 1;
  // pto: %pto18
  int64_t v90 = v15 * v17;
  // pto: %pto18
  int64_t v91 = v89 * v90;
  // pto: %pto18
  pto::Shape<1, 1, 1, -1, -1> v92 = pto::Shape<1, 1, 1, -1, -1>(v87, v88, v89, v15, v17);
  // pto: %pto18
  pto::Stride<-1, -1, -1, -1, -1> v93 = pto::Stride<-1, -1, -1, -1, -1>(v88 * v91, v91, v90, v17, v15);
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v94 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v92, v93);
  // pto: %pto19
  __gm__ float* v95 = PTOAS__GLOBAL_TENSOR_DATA(v94);
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 32> v96 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto19
  pto::Stride<32, 32, 32, 32, 1> v97 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v98 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v95, v96, v97);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v98, v79);
  // pto: %pto20
  const int64_t v99 = 1;
  // pto: %pto20
  const int64_t v100 = 1;
  // pto: %pto20
  const int64_t v101 = 1;
  // pto: %pto20
  int64_t v102 = v16 * v17;
  // pto: %pto20
  int64_t v103 = v101 * v102;
  // pto: %pto20
  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v16, v17);
  // pto: %pto20
  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v17, v15);
  // pto: %pto20
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v106 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v104, v105);
  // pto: %pto21
  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v106);
  // pto: %pto21
  unsigned v108 = 32;
  // pto: %pto21
  pto::Shape<1, 1, 1, 1, 32> v109 = pto::Shape<1, 1, 1, 1, 32>();
  // pto: %pto21
  pto::Stride<32, 32, 32, 32, 1> v110 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v107 + v108, v109, v110);
  pipe_barrier(PIPE_MTE3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  TSTORE(v111, v85);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}