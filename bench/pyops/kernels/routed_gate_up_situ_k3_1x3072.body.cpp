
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

static __aicore__ void k3_routed_situ(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 172032;
  const int64_t v5 = 159744;
  const int64_t v6 = 147456;
  const int64_t v7 = 135168;
  const int64_t v8 = 122880;
  const int64_t v9 = 110592;
  const int64_t v10 = 98304;
  const int64_t v11 = 86016;
  const int64_t v12 = 73728;
  const int64_t v13 = 61440;
  const int64_t v14 = 49152;
  const int64_t v15 = 36864;
  const int64_t v16 = 24576;
  const int64_t v17 = 12288;
  const int64_t v18 = 0;
  const float v19 = 100.0f;
  const float v20 = -0.0799999982f;
  const float v21 = -0.5f;
  const float v22 = -1.0f;
  const float v23 = 1.0f;
  const float v24 = 0.0f;
  // pto: %c1
  const int64_t v25 = 1;
  // pto: %c3072
  const int64_t v26 = 3072;
  // pto: %pto0
  const int64_t v27 = 1;
  // pto: %pto0
  const int64_t v28 = 1;
  // pto: %pto0
  const int64_t v29 = 1;
  // pto: %pto0
  int64_t v30 = v25 * v26;
  // pto: %pto0
  int64_t v31 = v29 * v30;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v32 = pto::Shape<1, 1, 1, -1, -1>(v27, v28, v29, v25, v26);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v33 = pto::Stride<-1, -1, -1, -1, -1>(v28 * v31, v31, v30, v26, v25);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v34 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v32, v33);
  // pto: %pto1
  __gm__ float* v35 = PTOAS__GLOBAL_TENSOR_DATA(v34);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 3072> v36 = pto::Shape<1, 1, 1, 1, 3072>();
  // pto: %pto1
  pto::Stride<3072, 3072, 3072, 3072, 1> v37 = pto::Stride<3072, 3072, 3072, 3072, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND> v38 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND>(v35, v36, v37);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v39;
  // pto: %pto2
  uint64_t v40 = (uint64_t) v18;
  TASSIGN(v39, v40);
  TLOAD(v39, v38);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto3
  const int64_t v41 = 1;
  // pto: %pto3
  const int64_t v42 = 1;
  // pto: %pto3
  const int64_t v43 = 1;
  // pto: %pto3
  int64_t v44 = v25 * v26;
  // pto: %pto3
  int64_t v45 = v43 * v44;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v46 = pto::Shape<1, 1, 1, -1, -1>(v41, v42, v43, v25, v26);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v47 = pto::Stride<-1, -1, -1, -1, -1>(v42 * v45, v45, v44, v26, v25);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v48 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v46, v47);
  // pto: %pto4
  __gm__ float* v49 = PTOAS__GLOBAL_TENSOR_DATA(v48);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 3072> v50 = pto::Shape<1, 1, 1, 1, 3072>();
  // pto: %pto4
  pto::Stride<3072, 3072, 3072, 3072, 1> v51 = pto::Stride<3072, 3072, 3072, 3072, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND> v52 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND>(v49, v50, v51);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v53;
  // pto: %pto5
  uint64_t v54 = (uint64_t) v17;
  TASSIGN(v53, v54);
  TLOAD(v53, v52);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto7
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v55;
  // pto: %pto7
  uint64_t v56 = (uint64_t) v16;
  TASSIGN(v55, v56);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMULS(v55, v39, v24);
  // pto: %pto8
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v57;
  // pto: %pto8
  uint64_t v58 = (uint64_t) v15;
  TASSIGN(v57, v58);
  TEXP(v57, v55);
  // pto: %pto10
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59;
  // pto: %pto10
  uint64_t v60 = (uint64_t) v14;
  TASSIGN(v59, v60);
  TADDS(v59, v57, v23);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v61;
  // pto: %pto12
  uint64_t v62 = (uint64_t) v13;
  TASSIGN(v61, v62);
  TMULS(v61, v39, v22);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v63;
  // pto: %pto13
  uint64_t v64 = (uint64_t) v12;
  TASSIGN(v63, v64);
  TEXP(v63, v61);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v65;
  // pto: %pto15
  uint64_t v66 = (uint64_t) v11;
  TASSIGN(v65, v66);
  TADDS(v65, v63, v23);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
  // pto: %pto16
  uint64_t v68 = (uint64_t) v10;
  TASSIGN(v67, v68);
  TDIV(v67, v57, v65);
  // pto: %pto18
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69;
  // pto: %pto18
  uint64_t v70 = (uint64_t) v9;
  TASSIGN(v69, v70);
  TMULS(v69, v39, v21);
  // pto: %pto19
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
  // pto: %pto19
  uint64_t v72 = (uint64_t) v8;
  TASSIGN(v71, v72);
  TEXP(v71, v69);
  // pto: %pto21
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
  // pto: %pto21
  uint64_t v74 = (uint64_t) v7;
  TASSIGN(v73, v74);
  TADDS(v73, v71, v23);
  // pto: %pto22
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
  // pto: %pto22
  uint64_t v76 = (uint64_t) v6;
  TASSIGN(v75, v76);
  TDIV(v75, v59, v73);
  // pto: %pto24
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77;
  // pto: %pto24
  uint64_t v78 = (uint64_t) v5;
  TASSIGN(v77, v78);
  TSUBS(v77, v75, v23);
  // pto: %pto25
  Tile<TileType::Vec, float, 1, 3072, BLayout::RowMajor, 1, 3072, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79;
  // pto: %pto25
  uint64_t v80 = (uint64_t) v4;
  TASSIGN(v79, v80);
  TMUL(v79, v77, v67);
  pipe_barrier(PIPE_V);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMULS(v55, v53, v20);
  TEXP(v61, v55);
  TADDS(v63, v61, v23);
  TDIV(v65, v59, v63);
  TSUBS(v57, v65, v23);
  TMUL(v39, v79, v57);
  TMULS(v69, v39, v19);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto30
  const int64_t v81 = 1;
  // pto: %pto30
  const int64_t v82 = 1;
  // pto: %pto30
  const int64_t v83 = 1;
  // pto: %pto30
  int64_t v84 = v25 * v26;
  // pto: %pto30
  int64_t v85 = v83 * v84;
  // pto: %pto30
  pto::Shape<1, 1, 1, -1, -1> v86 = pto::Shape<1, 1, 1, -1, -1>(v81, v82, v83, v25, v26);
  // pto: %pto30
  pto::Stride<-1, -1, -1, -1, -1> v87 = pto::Stride<-1, -1, -1, -1, -1>(v82 * v85, v85, v84, v26, v25);
  // pto: %pto30
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v88 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v86, v87);
  // pto: %pto31
  __gm__ float* v89 = PTOAS__GLOBAL_TENSOR_DATA(v88);
  // pto: %pto31
  pto::Shape<1, 1, 1, 1, 3072> v90 = pto::Shape<1, 1, 1, 1, 3072>();
  // pto: %pto31
  pto::Stride<3072, 3072, 3072, 3072, 1> v91 = pto::Stride<3072, 3072, 3072, 3072, 1>();
  // pto: %pto31
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND> v92 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 3072>, pto::Stride<3072, 3072, 3072, 3072, 1>, pto::Layout::ND>(v89, v90, v91);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v92, v69);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}