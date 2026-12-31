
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

static __aicore__ void v41_attn_decode(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 157440;
  const int64_t v6 = 149248;
  const int64_t v7 = 108032;
  const int64_t v8 = 99840;
  const int64_t v9 = 49152;
  const int64_t v10 = 148992;
  const int64_t v11 = 99584;
  const int64_t v12 = 99328;
  const int64_t v13 = 99072;
  const int64_t v14 = 98560;
  const int64_t v15 = 98816;
  const int64_t v16 = 16384;
  const int64_t v17 = 132608;
  const int64_t v18 = 116224;
  const int64_t v19 = 82176;
  const int64_t v20 = 0;
  const int64_t v21 = 65792;
  const int64_t v22 = 49408;
  const int64_t v23 = 32768;
  const float v24 = 0.125f;
  const float v25 = 1.0f;
  const float v26 = 0.0f;
  const float v27 = 0.0441941731f;
  // pto: %c1
  const int64_t v28 = 1;
  // pto: %c8
  const int64_t v29 = 8;
  // pto: %c512
  const int64_t v30 = 512;
  // pto: %pto0
  const int64_t v31 = 1;
  // pto: %pto0
  const int64_t v32 = 1;
  // pto: %pto0
  const int64_t v33 = 1;
  // pto: %pto0
  int64_t v34 = v28 * v30;
  // pto: %pto0
  int64_t v35 = v33 * v34;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v36 = pto::Shape<1, 1, 1, -1, -1>(v31, v32, v33, v28, v30);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v37 = pto::Stride<-1, -1, -1, -1, -1>(v32 * v35, v35, v34, v30, v28);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v38 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v36, v37);
  // pto: %pto1
  const int64_t v39 = 1;
  // pto: %pto1
  const int64_t v40 = 1;
  // pto: %pto1
  const int64_t v41 = 1;
  // pto: %pto1
  int64_t v42 = v29 * v30;
  // pto: %pto1
  int64_t v43 = v41 * v42;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v29, v30);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v30, v28);
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v44, v45);
  // pto: %pto5
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v47;
  // pto: %pto5
  uint64_t v48 = (uint64_t) v23;
  TASSIGN(v47, v48);
  // pto: %pto6
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v49;
  // pto: %pto6
  uint64_t v50 = (uint64_t) v22;
  TASSIGN(v49, v50);
  // pto: %pto7
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, 8, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v51;
  // pto: %pto7
  uint64_t v52 = (uint64_t) v21;
  TASSIGN(v51, v52);
  // pto: %pto8
  Tile<TileType::Vec, float, 512, 8, BLayout::RowMajor, 512, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v53;
  // pto: %pto8
  uint64_t v54 = (uint64_t) v20;
  TASSIGN(v53, v54);
  // pto: %pto9
  Tile<TileType::Vec, float, 512, 8, BLayout::RowMajor, 512, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v55;
  // pto: %pto9
  uint64_t v56 = (uint64_t) v19;
  TASSIGN(v55, v56);
  // pto: %pto10
  Tile<TileType::Vec, float, 512, 8, BLayout::RowMajor, 512, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v57;
  // pto: %pto10
  uint64_t v58 = (uint64_t) v18;
  TASSIGN(v57, v58);
  // pto: %pto11
  Tile<TileType::Vec, float, 512, 8, BLayout::RowMajor, 512, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59;
  // pto: %pto11
  uint64_t v60 = (uint64_t) v17;
  TASSIGN(v59, v60);
  // pto: %pto12
  uint64_t v61 = (uint64_t) v16;
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v62;
  // pto: %pto13
  uint64_t v63 = (uint64_t) v15;
  TASSIGN(v62, v63);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v64;
  // pto: %pto14
  uint64_t v65 = (uint64_t) v14;
  TASSIGN(v64, v65);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66;
  // pto: %pto15
  uint64_t v67 = (uint64_t) v13;
  TASSIGN(v66, v67);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
  // pto: %pto16
  uint64_t v69 = (uint64_t) v12;
  TASSIGN(v68, v69);
  // pto: %pto17
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v70;
  // pto: %pto17
  uint64_t v71 = (uint64_t) v11;
  TASSIGN(v70, v71);
  // pto: %pto18
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72;
  // pto: %pto18
  uint64_t v73 = (uint64_t) v10;
  TASSIGN(v72, v73);
  // pto: %pto19
  __gm__ float* v74 = PTOAS__GLOBAL_TENSOR_DATA(v38);
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 512> v75 = pto::Shape<1, 1, 1, 1, 512>();
  // pto: %pto19
  pto::Stride<512, 512, 512, 512, 1> v76 = pto::Stride<512, 512, 512, 512, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v77 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v74, v75, v76);
  // pto: %pto20
  Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v78;
  // pto: %pto20
  uint64_t v79 = (uint64_t) v16;
  TASSIGN(v78, v79);
  TLOAD(v78, v77);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TCOLEXPAND(v47, v78);
  pipe_barrier(PIPE_ALL);
  // pto: %pto21
  const int64_t v80 = 1;
  // pto: %pto21
  const int64_t v81 = 1;
  // pto: %pto21
  const int64_t v82 = 1;
  // pto: %pto21
  int64_t v83 = v28 * v29;
  // pto: %pto21
  int64_t v84 = v82 * v83;
  // pto: %pto21
  pto::Shape<1, 1, 1, -1, -1> v85 = pto::Shape<1, 1, 1, -1, -1>(v80, v81, v82, v28, v29);
  // pto: %pto21
  pto::Stride<-1, -1, -1, -1, -1> v86 = pto::Stride<-1, -1, -1, -1, -1>(v81 * v84, v84, v83, v29, v28);
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v87 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v85, v86);
  // pto: %pto22
  __gm__ float* v88 = PTOAS__GLOBAL_TENSOR_DATA(v87);
  // pto: %pto22
  pto::Shape<1, 1, 1, 1, 8> v89 = pto::Shape<1, 1, 1, 1, 8>();
  // pto: %pto22
  pto::Stride<8, 8, 8, 8, 1> v90 = pto::Stride<8, 8, 8, 8, 1>();
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND>(v88, v89, v90);
  // pto: %pto23
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v92;
  // pto: %pto23
  uint64_t v93 = (uint64_t) v9;
  TASSIGN(v92, v93);
  TLOAD(v92, v91);
  pipe_barrier(PIPE_ALL);
  // pto: %pto24
  __gm__ float* v94 = PTOAS__GLOBAL_TENSOR_DATA(v46);
  // pto: %pto24
  pto::Shape<1, 1, 1, 8, 512> v95 = pto::Shape<1, 1, 1, 8, 512>();
  // pto: %pto24
  pto::Stride<4096, 4096, 4096, 512, 1> v96 = pto::Stride<4096, 4096, 4096, 512, 1>();
  // pto: %pto24
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v97 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v94, v95, v96);
  TLOAD(v49, v97);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v51, v49, v47);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  TTRANS(v55, v51, v53);
  pipe_barrier(PIPE_ALL);
  TCOLSUM(v64, v55);
  pipe_barrier(PIPE_V);
  TMULS(v62, v64, v27);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TMOV(v66, v62);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TMAX(v68, v66, v92);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TROWMAX(v70, v68, v64);
  pipe_barrier(PIPE_ALL);
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v98;
  uint64_t v99 = (uint64_t) v8;
  TASSIGN(v98, v99);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v62, v92, v70, v98);
  pipe_barrier(PIPE_V);
  TEXP(v64, v62);
  pipe_barrier(PIPE_V);
  TMULS(v66, v64, v24);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v49, v97);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TMUL(v51, v49, v47);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  TTRANS(v55, v51, v53);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TCOLSUM(v64, v55);
  pipe_barrier(PIPE_V);
  TMULS(v62, v64, v27);
  pipe_barrier(PIPE_ALL);
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v100;
  uint64_t v101 = (uint64_t) v7;
  TASSIGN(v100, v101);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v64, v62, v70, v100);
  pipe_barrier(PIPE_V);
  TEXP(v62, v64);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TADD(v68, v66, v62);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v49, v97);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TTRANS(v55, v49, v53);
  TCOLEXPAND(v57, v62);
  pipe_barrier(PIPE_ALL);
  TMUL(v53, v55, v57);
  pipe_barrier(PIPE_ALL);
  TMOV(v59, v53);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TROWSUM(v72, v68, v64);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TMULS(v62, v64, v26);
  pipe_barrier(PIPE_V);
  TADDS(v64, v62, v25);
  Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v102;
  uint64_t v103 = (uint64_t) v6;
  TASSIGN(v102, v103);
  pipe_barrier(PIPE_V);
  TROWEXPANDDIV(v62, v64, v72, v102);
  pipe_barrier(PIPE_ALL);
  pipe_barrier(PIPE_V);
  TCOLEXPAND(v57, v62);
  pipe_barrier(PIPE_ALL);
  TMUL(v53, v59, v57);
  pipe_barrier(PIPE_ALL);
  // pto: %pto28
  Tile<TileType::Vec, float, 512, 1, BLayout::ColMajor, 512, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v104;
  // pto: %pto28
  uint64_t v105 = (uint64_t) v5;
  TASSIGN(v104, v105);
  pipe_barrier(PIPE_V);
  TROWSUM(v104, v53, v57);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  // pto: %pto29
  const int64_t v106 = 1;
  // pto: %pto29
  const int64_t v107 = 1;
  // pto: %pto29
  const int64_t v108 = 1;
  // pto: %pto29
  int64_t v109 = v30 * v28;
  // pto: %pto29
  int64_t v110 = v108 * v109;
  // pto: %pto29
  pto::Shape<1, 1, 1, -1, -1> v111 = pto::Shape<1, 1, 1, -1, -1>(v106, v107, v108, v30, v28);
  // pto: %pto29
  pto::Stride<-1, -1, -1, -1, -1> v112 = pto::Stride<-1, -1, -1, -1, -1>(v107 * v110, v110, v109, v28, v28);
  // pto: %pto29
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v113 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v4, v111, v112);
  // pto: %pto30
  __gm__ float* v114 = PTOAS__GLOBAL_TENSOR_DATA(v113);
  // pto: %pto30
  pto::Shape<1, 1, 1, 512, 1> v115 = pto::Shape<1, 1, 1, 512, 1>();
  // pto: %pto30
  pto::Stride<512, 512, 512, 1, 1> v116 = pto::Stride<512, 512, 512, 1, 1>();
  // pto: %pto30
  GlobalTensor<float, pto::Shape<1, 1, 1, 512, 1>, pto::Stride<512, 512, 512, 1, 1>, pto::Layout::DN> v117 = GlobalTensor<float, pto::Shape<1, 1, 1, 512, 1>, pto::Stride<512, 512, 512, 1, 1>, pto::Layout::DN>(v114, v115, v116);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v117, v104);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}