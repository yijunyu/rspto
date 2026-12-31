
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

static __aicore__ void k3_lm_head_163840(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 163840;
  const int64_t v5 = 0;
  const int64_t v6 = 131072;
  const int64_t v7 = 98304;
  const int64_t v8 = 65536;
  const int64_t v9 = 32768;
  // pto: %c1
  const int64_t v10 = 1;
  // pto: %c163840
  const int64_t v11 = 163840;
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
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v28;
  // pto: %pto2
  uint64_t v29 = (uint64_t) v9;
  TASSIGN(v28, v29);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v30;
  // pto: %pto3
  uint64_t v31 = (uint64_t) v8;
  TASSIGN(v30, v31);
  // pto: %pto4
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v32;
  // pto: %pto4
  uint64_t v33 = (uint64_t) v7;
  TASSIGN(v32, v33);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v34;
  // pto: %pto5
  uint64_t v35 = (uint64_t) v6;
  TASSIGN(v34, v35);
  // pto: %pto6
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v36;
  // pto: %pto6
  uint64_t v37 = (uint64_t) v5;
  TASSIGN(v36, v37);
  // pto: %pto7
  __gm__ float* v38 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 8192> v39 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto7
  pto::Stride<163840, 163840, 163840, 163840, 1> v40 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v41 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v38, v39, v40);
  TLOAD(v28, v41);
  // pto: %pto8
  __gm__ float* v42 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto8
  pto::Shape<1, 1, 1, 1, 8192> v43 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto8
  pto::Stride<163840, 163840, 163840, 163840, 1> v44 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v45 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v42, v43, v44);
  TLOAD(v30, v45);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v32, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto9
  __gm__ float* v46 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto9
  unsigned v47 = 8192;
  // pto: %pto9
  pto::Shape<1, 1, 1, 1, 8192> v48 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto9
  pto::Stride<163840, 163840, 163840, 163840, 1> v49 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v50 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v46 + v47, v48, v49);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v50);
  // pto: %pto10
  __gm__ float* v51 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto10
  unsigned v52 = 8192;
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 8192> v53 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto10
  pto::Stride<163840, 163840, 163840, 163840, 1> v54 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v55 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v51 + v52, v53, v54);
  TLOAD(v30, v55);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TADD(v32, v32, v34);
  // pto: %pto11
  __gm__ float* v56 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto11
  unsigned v57 = 16384;
  // pto: %pto11
  pto::Shape<1, 1, 1, 1, 8192> v58 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto11
  pto::Stride<163840, 163840, 163840, 163840, 1> v59 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v60 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v56 + v57, v58, v59);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v28, v60);
  // pto: %pto12
  __gm__ float* v61 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto12
  unsigned v62 = 16384;
  // pto: %pto12
  pto::Shape<1, 1, 1, 1, 8192> v63 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto12
  pto::Stride<163840, 163840, 163840, 163840, 1> v64 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v65 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v61 + v62, v63, v64);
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
  unsigned v67 = 24576;
  // pto: %pto13
  pto::Shape<1, 1, 1, 1, 8192> v68 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto13
  pto::Stride<163840, 163840, 163840, 163840, 1> v69 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto13
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v70 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v66 + v67, v68, v69);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v28, v70);
  // pto: %pto14
  __gm__ float* v71 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto14
  unsigned v72 = 24576;
  // pto: %pto14
  pto::Shape<1, 1, 1, 1, 8192> v73 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto14
  pto::Stride<163840, 163840, 163840, 163840, 1> v74 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto14
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v75 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v71 + v72, v73, v74);
  TLOAD(v30, v75);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TADD(v32, v32, v34);
  // pto: %pto15
  __gm__ float* v76 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto15
  unsigned v77 = 32768;
  // pto: %pto15
  pto::Shape<1, 1, 1, 1, 8192> v78 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto15
  pto::Stride<163840, 163840, 163840, 163840, 1> v79 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v80 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v76 + v77, v78, v79);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v28, v80);
  // pto: %pto16
  __gm__ float* v81 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto16
  unsigned v82 = 32768;
  // pto: %pto16
  pto::Shape<1, 1, 1, 1, 8192> v83 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto16
  pto::Stride<163840, 163840, 163840, 163840, 1> v84 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto16
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v81 + v82, v83, v84);
  TLOAD(v30, v85);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TADD(v32, v32, v34);
  // pto: %pto17
  __gm__ float* v86 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto17
  unsigned v87 = 40960;
  // pto: %pto17
  pto::Shape<1, 1, 1, 1, 8192> v88 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto17
  pto::Stride<163840, 163840, 163840, 163840, 1> v89 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto17
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v90 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v86 + v87, v88, v89);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v28, v90);
  // pto: %pto18
  __gm__ float* v91 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto18
  unsigned v92 = 40960;
  // pto: %pto18
  pto::Shape<1, 1, 1, 1, 8192> v93 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto18
  pto::Stride<163840, 163840, 163840, 163840, 1> v94 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v95 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v91 + v92, v93, v94);
  TLOAD(v30, v95);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TADD(v32, v32, v34);
  // pto: %pto19
  __gm__ float* v96 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto19
  unsigned v97 = 49152;
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 8192> v98 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto19
  pto::Stride<163840, 163840, 163840, 163840, 1> v99 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v100 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v96 + v97, v98, v99);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v28, v100);
  // pto: %pto20
  __gm__ float* v101 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto20
  unsigned v102 = 49152;
  // pto: %pto20
  pto::Shape<1, 1, 1, 1, 8192> v103 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto20
  pto::Stride<163840, 163840, 163840, 163840, 1> v104 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto20
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v105 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v101 + v102, v103, v104);
  TLOAD(v30, v105);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TADD(v32, v32, v34);
  // pto: %pto21
  __gm__ float* v106 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto21
  unsigned v107 = 57344;
  // pto: %pto21
  pto::Shape<1, 1, 1, 1, 8192> v108 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto21
  pto::Stride<163840, 163840, 163840, 163840, 1> v109 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v110 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v106 + v107, v108, v109);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v28, v110);
  // pto: %pto22
  __gm__ float* v111 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto22
  unsigned v112 = 57344;
  // pto: %pto22
  pto::Shape<1, 1, 1, 1, 8192> v113 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto22
  pto::Stride<163840, 163840, 163840, 163840, 1> v114 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v115 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v111 + v112, v113, v114);
  TLOAD(v30, v115);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TADD(v32, v32, v34);
  // pto: %pto23
  __gm__ float* v116 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto23
  unsigned v117 = 65536;
  // pto: %pto23
  pto::Shape<1, 1, 1, 1, 8192> v118 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto23
  pto::Stride<163840, 163840, 163840, 163840, 1> v119 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto23
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v120 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v116 + v117, v118, v119);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TLOAD(v28, v120);
  // pto: %pto24
  __gm__ float* v121 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto24
  unsigned v122 = 65536;
  // pto: %pto24
  pto::Shape<1, 1, 1, 1, 8192> v123 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto24
  pto::Stride<163840, 163840, 163840, 163840, 1> v124 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto24
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v125 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v121 + v122, v123, v124);
  TLOAD(v30, v125);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto25
  __gm__ float* v126 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto25
  unsigned v127 = 73728;
  // pto: %pto25
  pto::Shape<1, 1, 1, 1, 8192> v128 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto25
  pto::Stride<163840, 163840, 163840, 163840, 1> v129 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto25
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v130 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v126 + v127, v128, v129);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v130);
  // pto: %pto26
  __gm__ float* v131 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto26
  unsigned v132 = 73728;
  // pto: %pto26
  pto::Shape<1, 1, 1, 1, 8192> v133 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto26
  pto::Stride<163840, 163840, 163840, 163840, 1> v134 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto26
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v135 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v131 + v132, v133, v134);
  TLOAD(v30, v135);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto27
  __gm__ float* v136 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto27
  unsigned v137 = 81920;
  // pto: %pto27
  pto::Shape<1, 1, 1, 1, 8192> v138 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto27
  pto::Stride<163840, 163840, 163840, 163840, 1> v139 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto27
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v140 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v136 + v137, v138, v139);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v140);
  // pto: %pto28
  __gm__ float* v141 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto28
  unsigned v142 = 81920;
  // pto: %pto28
  pto::Shape<1, 1, 1, 1, 8192> v143 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto28
  pto::Stride<163840, 163840, 163840, 163840, 1> v144 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto28
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v145 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v141 + v142, v143, v144);
  TLOAD(v30, v145);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto29
  __gm__ float* v146 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto29
  unsigned v147 = 90112;
  // pto: %pto29
  pto::Shape<1, 1, 1, 1, 8192> v148 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto29
  pto::Stride<163840, 163840, 163840, 163840, 1> v149 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto29
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v150 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v146 + v147, v148, v149);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v150);
  // pto: %pto30
  __gm__ float* v151 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto30
  unsigned v152 = 90112;
  // pto: %pto30
  pto::Shape<1, 1, 1, 1, 8192> v153 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto30
  pto::Stride<163840, 163840, 163840, 163840, 1> v154 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto30
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v155 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v151 + v152, v153, v154);
  TLOAD(v30, v155);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto31
  __gm__ float* v156 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto31
  unsigned v157 = 98304;
  // pto: %pto31
  pto::Shape<1, 1, 1, 1, 8192> v158 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto31
  pto::Stride<163840, 163840, 163840, 163840, 1> v159 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto31
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v160 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v156 + v157, v158, v159);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v160);
  // pto: %pto32
  __gm__ float* v161 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto32
  unsigned v162 = 98304;
  // pto: %pto32
  pto::Shape<1, 1, 1, 1, 8192> v163 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto32
  pto::Stride<163840, 163840, 163840, 163840, 1> v164 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto32
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v165 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v161 + v162, v163, v164);
  TLOAD(v30, v165);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto33
  __gm__ float* v166 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto33
  unsigned v167 = 106496;
  // pto: %pto33
  pto::Shape<1, 1, 1, 1, 8192> v168 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto33
  pto::Stride<163840, 163840, 163840, 163840, 1> v169 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto33
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v170 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v166 + v167, v168, v169);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v170);
  // pto: %pto34
  __gm__ float* v171 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto34
  unsigned v172 = 106496;
  // pto: %pto34
  pto::Shape<1, 1, 1, 1, 8192> v173 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto34
  pto::Stride<163840, 163840, 163840, 163840, 1> v174 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto34
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v175 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v171 + v172, v173, v174);
  TLOAD(v30, v175);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto35
  __gm__ float* v176 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto35
  unsigned v177 = 114688;
  // pto: %pto35
  pto::Shape<1, 1, 1, 1, 8192> v178 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto35
  pto::Stride<163840, 163840, 163840, 163840, 1> v179 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto35
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v180 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v176 + v177, v178, v179);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v180);
  // pto: %pto36
  __gm__ float* v181 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto36
  unsigned v182 = 114688;
  // pto: %pto36
  pto::Shape<1, 1, 1, 1, 8192> v183 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto36
  pto::Stride<163840, 163840, 163840, 163840, 1> v184 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto36
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v185 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v181 + v182, v183, v184);
  TLOAD(v30, v185);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto37
  __gm__ float* v186 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto37
  unsigned v187 = 122880;
  // pto: %pto37
  pto::Shape<1, 1, 1, 1, 8192> v188 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto37
  pto::Stride<163840, 163840, 163840, 163840, 1> v189 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto37
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v190 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v186 + v187, v188, v189);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v190);
  // pto: %pto38
  __gm__ float* v191 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto38
  unsigned v192 = 122880;
  // pto: %pto38
  pto::Shape<1, 1, 1, 1, 8192> v193 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto38
  pto::Stride<163840, 163840, 163840, 163840, 1> v194 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto38
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v195 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v191 + v192, v193, v194);
  TLOAD(v30, v195);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto39
  __gm__ float* v196 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto39
  unsigned v197 = 131072;
  // pto: %pto39
  pto::Shape<1, 1, 1, 1, 8192> v198 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto39
  pto::Stride<163840, 163840, 163840, 163840, 1> v199 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto39
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v200 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v196 + v197, v198, v199);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v200);
  // pto: %pto40
  __gm__ float* v201 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto40
  unsigned v202 = 131072;
  // pto: %pto40
  pto::Shape<1, 1, 1, 1, 8192> v203 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto40
  pto::Stride<163840, 163840, 163840, 163840, 1> v204 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto40
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v205 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v201 + v202, v203, v204);
  TLOAD(v30, v205);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto41
  __gm__ float* v206 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto41
  unsigned v207 = 139264;
  // pto: %pto41
  pto::Shape<1, 1, 1, 1, 8192> v208 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto41
  pto::Stride<163840, 163840, 163840, 163840, 1> v209 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto41
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v210 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v206 + v207, v208, v209);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v210);
  // pto: %pto42
  __gm__ float* v211 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto42
  unsigned v212 = 139264;
  // pto: %pto42
  pto::Shape<1, 1, 1, 1, 8192> v213 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto42
  pto::Stride<163840, 163840, 163840, 163840, 1> v214 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto42
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v215 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v211 + v212, v213, v214);
  TLOAD(v30, v215);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto43
  __gm__ float* v216 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto43
  unsigned v217 = 147456;
  // pto: %pto43
  pto::Shape<1, 1, 1, 1, 8192> v218 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto43
  pto::Stride<163840, 163840, 163840, 163840, 1> v219 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto43
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v220 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v216 + v217, v218, v219);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v220);
  // pto: %pto44
  __gm__ float* v221 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto44
  unsigned v222 = 147456;
  // pto: %pto44
  pto::Shape<1, 1, 1, 1, 8192> v223 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto44
  pto::Stride<163840, 163840, 163840, 163840, 1> v224 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto44
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v225 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v221 + v222, v223, v224);
  TLOAD(v30, v225);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v32, v32, v34);
  // pto: %pto45
  __gm__ float* v226 = PTOAS__GLOBAL_TENSOR_DATA(v19);
  // pto: %pto45
  unsigned v227 = 155648;
  // pto: %pto45
  pto::Shape<1, 1, 1, 1, 8192> v228 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto45
  pto::Stride<163840, 163840, 163840, 163840, 1> v229 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto45
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v230 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v226 + v227, v228, v229);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v28, v230);
  // pto: %pto46
  __gm__ float* v231 = PTOAS__GLOBAL_TENSOR_DATA(v27);
  // pto: %pto46
  unsigned v232 = 155648;
  // pto: %pto46
  pto::Shape<1, 1, 1, 1, 8192> v233 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto46
  pto::Stride<163840, 163840, 163840, 163840, 1> v234 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto46
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v235 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v231 + v232, v233, v234);
  TLOAD(v30, v235);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v34, v28, v30);
  TADD(v32, v32, v34);
  // pto: %pto47
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v236;
  // pto: %pto47
  uint64_t v237 = (uint64_t) v4;
  TASSIGN(v236, v237);
  TROWSUM(v236, v32, v36);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto48
  const int64_t v238 = 1;
  // pto: %pto48
  const int64_t v239 = 1;
  // pto: %pto48
  const int64_t v240 = 1;
  // pto: %pto48
  int64_t v241 = v10 * v10;
  // pto: %pto48
  int64_t v242 = v240 * v241;
  // pto: %pto48
  pto::Shape<1, 1, 1, -1, -1> v243 = pto::Shape<1, 1, 1, -1, -1>(v238, v239, v240, v10, v10);
  // pto: %pto48
  pto::Stride<-1, -1, -1, -1, -1> v244 = pto::Stride<-1, -1, -1, -1, -1>(v239 * v242, v242, v241, v10, v10);
  // pto: %pto48
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v245 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v243, v244);
  // pto: %pto49
  __gm__ float* v246 = PTOAS__GLOBAL_TENSOR_DATA(v245);
  // pto: %pto49
  pto::Shape<1, 1, 1, 1, 1> v247 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto49
  pto::Stride<1, 1, 1, 1, 1> v248 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto49
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN> v249 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::DN>(v246, v247, v248);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v249, v236);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}