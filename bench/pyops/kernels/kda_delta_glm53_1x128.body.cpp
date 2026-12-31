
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

static __aicore__ void glm53_kda_delta_128(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5) {
  using T = float;
  const int64_t v6 = 5376;
  const int64_t v7 = 4864;
  const int64_t v8 = 4352;
  const int64_t v9 = 3840;
  const int64_t v10 = 3328;
  const int64_t v11 = 3072;
  const int64_t v12 = 2560;
  const int64_t v13 = 2048;
  const int64_t v14 = 1536;
  const int64_t v15 = 1024;
  const int64_t v16 = 512;
  const int64_t v17 = 0;
  const float v18 = 0.5f;
  const float v19 = 1.0f;
  // pto: %c1
  const int64_t v20 = 1;
  // pto: %c128
  const int64_t v21 = 128;
  // pto: %pto0
  const int64_t v22 = 1;
  // pto: %pto0
  const int64_t v23 = 1;
  // pto: %pto0
  const int64_t v24 = 1;
  // pto: %pto0
  int64_t v25 = v20 * v21;
  // pto: %pto0
  int64_t v26 = v24 * v25;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v20, v21);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v21, v20);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v27, v28);
  // pto: %pto1
  __gm__ float* v30 = PTOAS__GLOBAL_TENSOR_DATA(v29);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 128> v31 = pto::Shape<1, 1, 1, 1, 128>();
  // pto: %pto1
  pto::Stride<128, 128, 128, 128, 1> v32 = pto::Stride<128, 128, 128, 128, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v33 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v30, v31, v32);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v34;
  // pto: %pto2
  uint64_t v35 = (uint64_t) v17;
  TASSIGN(v34, v35);
  TLOAD(v34, v33);
  // pto: %pto3
  const int64_t v36 = 1;
  // pto: %pto3
  const int64_t v37 = 1;
  // pto: %pto3
  const int64_t v38 = 1;
  // pto: %pto3
  int64_t v39 = v20 * v21;
  // pto: %pto3
  int64_t v40 = v38 * v39;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v41 = pto::Shape<1, 1, 1, -1, -1>(v36, v37, v38, v20, v21);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v42 = pto::Stride<-1, -1, -1, -1, -1>(v37 * v40, v40, v39, v21, v20);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v43 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v41, v42);
  // pto: %pto4
  __gm__ float* v44 = PTOAS__GLOBAL_TENSOR_DATA(v43);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 128> v45 = pto::Shape<1, 1, 1, 1, 128>();
  // pto: %pto4
  pto::Stride<128, 128, 128, 128, 1> v46 = pto::Stride<128, 128, 128, 128, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v47 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v44, v45, v46);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48;
  // pto: %pto5
  uint64_t v49 = (uint64_t) v16;
  TASSIGN(v48, v49);
  TLOAD(v48, v47);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto6
  const int64_t v50 = 1;
  // pto: %pto6
  const int64_t v51 = 1;
  // pto: %pto6
  const int64_t v52 = 1;
  // pto: %pto6
  int64_t v53 = v20 * v21;
  // pto: %pto6
  int64_t v54 = v52 * v53;
  // pto: %pto6
  pto::Shape<1, 1, 1, -1, -1> v55 = pto::Shape<1, 1, 1, -1, -1>(v50, v51, v52, v20, v21);
  // pto: %pto6
  pto::Stride<-1, -1, -1, -1, -1> v56 = pto::Stride<-1, -1, -1, -1, -1>(v51 * v54, v54, v53, v21, v20);
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v57 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v55, v56);
  // pto: %pto7
  __gm__ float* v58 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 128> v59 = pto::Shape<1, 1, 1, 1, 128>();
  // pto: %pto7
  pto::Stride<128, 128, 128, 128, 1> v60 = pto::Stride<128, 128, 128, 128, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v58, v59, v60);
  // pto: %pto8
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v62;
  // pto: %pto8
  uint64_t v63 = (uint64_t) v15;
  TASSIGN(v62, v63);
  TLOAD(v62, v61);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto9
  const int64_t v64 = 1;
  // pto: %pto9
  const int64_t v65 = 1;
  // pto: %pto9
  const int64_t v66 = 1;
  // pto: %pto9
  int64_t v67 = v20 * v21;
  // pto: %pto9
  int64_t v68 = v66 * v67;
  // pto: %pto9
  pto::Shape<1, 1, 1, -1, -1> v69 = pto::Shape<1, 1, 1, -1, -1>(v64, v65, v66, v20, v21);
  // pto: %pto9
  pto::Stride<-1, -1, -1, -1, -1> v70 = pto::Stride<-1, -1, -1, -1, -1>(v65 * v68, v68, v67, v21, v20);
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v71 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v69, v70);
  // pto: %pto10
  __gm__ float* v72 = PTOAS__GLOBAL_TENSOR_DATA(v71);
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 128> v73 = pto::Shape<1, 1, 1, 1, 128>();
  // pto: %pto10
  pto::Stride<128, 128, 128, 128, 1> v74 = pto::Stride<128, 128, 128, 128, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v75 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v72, v73, v74);
  // pto: %pto11
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto11
  uint64_t v77 = (uint64_t) v14;
  TASSIGN(v76, v77);
  TLOAD(v76, v75);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v78;
  // pto: %pto12
  uint64_t v79 = (uint64_t) v13;
  TASSIGN(v78, v79);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v78, v34, v48);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v80;
  // pto: %pto13
  uint64_t v81 = (uint64_t) v12;
  TASSIGN(v80, v81);
  // pto: %pto14
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v82;
  // pto: %pto14
  uint64_t v83 = (uint64_t) v11;
  TASSIGN(v82, v83);
  pipe_barrier(PIPE_V);
  TROWSUM(v82, v78, v80);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v84;
  // pto: %pto15
  uint64_t v85 = (uint64_t) v10;
  TASSIGN(v84, v85);
  pipe_barrier(PIPE_V);
  TROWEXPAND(v84, v82);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v86;
  // pto: %pto16
  uint64_t v87 = (uint64_t) v9;
  TASSIGN(v86, v87);
  pipe_barrier(PIPE_V);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v86, v84, v62);
  // pto: %pto18
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v88;
  // pto: %pto18
  uint64_t v89 = (uint64_t) v8;
  TASSIGN(v88, v89);
  pipe_barrier(PIPE_V);
  TMULS(v88, v86, v19);
  // pto: %pto20
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v90;
  // pto: %pto20
  uint64_t v91 = (uint64_t) v7;
  TASSIGN(v90, v91);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TMULS(v90, v76, v18);
  // pto: %pto21
  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v92;
  // pto: %pto21
  uint64_t v93 = (uint64_t) v6;
  TASSIGN(v92, v93);
  pipe_barrier(PIPE_V);
  TADD(v92, v90, v88);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto22
  const int64_t v94 = 1;
  // pto: %pto22
  const int64_t v95 = 1;
  // pto: %pto22
  const int64_t v96 = 1;
  // pto: %pto22
  int64_t v97 = v20 * v21;
  // pto: %pto22
  int64_t v98 = v96 * v97;
  // pto: %pto22
  pto::Shape<1, 1, 1, -1, -1> v99 = pto::Shape<1, 1, 1, -1, -1>(v94, v95, v96, v20, v21);
  // pto: %pto22
  pto::Stride<-1, -1, -1, -1, -1> v100 = pto::Stride<-1, -1, -1, -1, -1>(v95 * v98, v98, v97, v21, v20);
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v99, v100);
  // pto: %pto23
  __gm__ float* v102 = PTOAS__GLOBAL_TENSOR_DATA(v101);
  // pto: %pto23
  pto::Shape<1, 1, 1, 1, 128> v103 = pto::Shape<1, 1, 1, 1, 128>();
  // pto: %pto23
  pto::Stride<128, 128, 128, 128, 1> v104 = pto::Stride<128, 128, 128, 128, 1>();
  // pto: %pto23
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v105 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v102, v103, v104);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v105, v92);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}