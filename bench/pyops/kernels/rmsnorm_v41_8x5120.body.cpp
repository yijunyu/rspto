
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

static __aicore__ void bm_rmsnorm_8_5120(__gm__ float* v1, __gm__ float* v2) {
  using T = float;
  const int64_t v3 = 176896;
  const int64_t v4 = 176640;
  const int64_t v5 = 176384;
  const int64_t v6 = 176128;
  const int64_t v7 = 167936;
  const int64_t v8 = 172032;
  const int64_t v9 = 163840;
  const int64_t v10 = 0;
  const float v11 = 9.99999997E-7f;
  const float v12 = 1.9531E-4f;
  // pto: %c1
  const int64_t v13 = 1;
  // pto: %c8
  const int64_t v14 = 8;
  // pto: %c5120
  const int64_t v15 = 5120;
  // pto: %pto0
  const int64_t v16 = 1;
  // pto: %pto0
  const int64_t v17 = 1;
  // pto: %pto0
  const int64_t v18 = 1;
  // pto: %pto0
  int64_t v19 = v14 * v15;
  // pto: %pto0
  int64_t v20 = v18 * v19;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v21 = pto::Shape<1, 1, 1, -1, -1>(v16, v17, v18, v14, v15);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v22 = pto::Stride<-1, -1, -1, -1, -1>(v17 * v20, v20, v19, v15, v13);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v23 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v21, v22);
  // pto: %pto1
  __gm__ float* v24 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto1
  pto::Shape<1, 1, 1, 8, 5120> v25 = pto::Shape<1, 1, 1, 8, 5120>();
  // pto: %pto1
  pto::Stride<40960, 40960, 40960, 5120, 1> v26 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 5120>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v27 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 5120>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v24, v25, v26);
  // pto: %pto2
  Tile<TileType::Vec, float, 8, 5120, BLayout::RowMajor, 8, 5120, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v28;
  // pto: %pto2
  uint64_t v29 = (uint64_t) v10;
  TASSIGN(v28, v29);
  TLOAD(v28, v27);
  // pto: %pto3
  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v30;
  // pto: %pto3
  uint64_t v31 = (uint64_t) v9;
  TASSIGN(v30, v31);
  // pto: %pto4
  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v32;
  // pto: %pto4
  uint64_t v33 = (uint64_t) v8;
  TASSIGN(v32, v33);
  // pto: %pto5
  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v34;
  // pto: %pto5
  uint64_t v35 = (uint64_t) v7;
  TASSIGN(v34, v35);
  // pto: %pto6
  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v36;
  // pto: %pto6
  uint64_t v37 = (uint64_t) v10;
  TASSIGN(v36, v37);
  // pto: %pto7
  __gm__ float* v38 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto7
  pto::Shape<1, 1, 1, 8, 128> v39 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto7
  pto::Stride<40960, 40960, 40960, 5120, 1> v40 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v41 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v38, v39, v40);
  TLOAD(v30, v41);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v34, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto8
  __gm__ float* v42 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto8
  unsigned v43 = 128;
  // pto: %pto8
  pto::Shape<1, 1, 1, 8, 128> v44 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto8
  pto::Stride<40960, 40960, 40960, 5120, 1> v45 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v42 + v43, v44, v45);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v46);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TADD(v34, v34, v32);
  // pto: %pto9
  __gm__ float* v47 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto9
  unsigned v48 = 256;
  // pto: %pto9
  pto::Shape<1, 1, 1, 8, 128> v49 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto9
  pto::Stride<40960, 40960, 40960, 5120, 1> v50 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v47 + v48, v49, v50);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v30, v51);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TADD(v34, v34, v32);
  // pto: %pto10
  __gm__ float* v52 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto10
  unsigned v53 = 384;
  // pto: %pto10
  pto::Shape<1, 1, 1, 8, 128> v54 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto10
  pto::Stride<40960, 40960, 40960, 5120, 1> v55 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v52 + v53, v54, v55);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v30, v56);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TADD(v34, v34, v32);
  // pto: %pto11
  __gm__ float* v57 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto11
  unsigned v58 = 512;
  // pto: %pto11
  pto::Shape<1, 1, 1, 8, 128> v59 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto11
  pto::Stride<40960, 40960, 40960, 5120, 1> v60 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v57 + v58, v59, v60);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v30, v61);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TADD(v34, v34, v32);
  // pto: %pto12
  __gm__ float* v62 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto12
  unsigned v63 = 640;
  // pto: %pto12
  pto::Shape<1, 1, 1, 8, 128> v64 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto12
  pto::Stride<40960, 40960, 40960, 5120, 1> v65 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v66 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v62 + v63, v64, v65);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v30, v66);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TADD(v34, v34, v32);
  // pto: %pto13
  __gm__ float* v67 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto13
  unsigned v68 = 768;
  // pto: %pto13
  pto::Shape<1, 1, 1, 8, 128> v69 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto13
  pto::Stride<40960, 40960, 40960, 5120, 1> v70 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto13
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v71 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v67 + v68, v69, v70);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v30, v71);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TADD(v34, v34, v32);
  // pto: %pto14
  __gm__ float* v72 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto14
  unsigned v73 = 896;
  // pto: %pto14
  pto::Shape<1, 1, 1, 8, 128> v74 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto14
  pto::Stride<40960, 40960, 40960, 5120, 1> v75 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto14
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v76 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v72 + v73, v74, v75);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v30, v76);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TADD(v34, v34, v32);
  // pto: %pto15
  __gm__ float* v77 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto15
  unsigned v78 = 1024;
  // pto: %pto15
  pto::Shape<1, 1, 1, 8, 128> v79 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto15
  pto::Stride<40960, 40960, 40960, 5120, 1> v80 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v81 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v77 + v78, v79, v80);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TLOAD(v30, v81);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto16
  __gm__ float* v82 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto16
  unsigned v83 = 1152;
  // pto: %pto16
  pto::Shape<1, 1, 1, 8, 128> v84 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto16
  pto::Stride<40960, 40960, 40960, 5120, 1> v85 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto16
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v86 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v82 + v83, v84, v85);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v86);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto17
  __gm__ float* v87 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto17
  unsigned v88 = 1280;
  // pto: %pto17
  pto::Shape<1, 1, 1, 8, 128> v89 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto17
  pto::Stride<40960, 40960, 40960, 5120, 1> v90 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto17
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v87 + v88, v89, v90);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v91);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto18
  __gm__ float* v92 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto18
  unsigned v93 = 1408;
  // pto: %pto18
  pto::Shape<1, 1, 1, 8, 128> v94 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto18
  pto::Stride<40960, 40960, 40960, 5120, 1> v95 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v96 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v92 + v93, v94, v95);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v96);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto19
  __gm__ float* v97 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto19
  unsigned v98 = 1536;
  // pto: %pto19
  pto::Shape<1, 1, 1, 8, 128> v99 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto19
  pto::Stride<40960, 40960, 40960, 5120, 1> v100 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v97 + v98, v99, v100);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v101);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto20
  __gm__ float* v102 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto20
  unsigned v103 = 1664;
  // pto: %pto20
  pto::Shape<1, 1, 1, 8, 128> v104 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto20
  pto::Stride<40960, 40960, 40960, 5120, 1> v105 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto20
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v106 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v102 + v103, v104, v105);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v106);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto21
  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto21
  unsigned v108 = 1792;
  // pto: %pto21
  pto::Shape<1, 1, 1, 8, 128> v109 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto21
  pto::Stride<40960, 40960, 40960, 5120, 1> v110 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v107 + v108, v109, v110);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v111);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto22
  __gm__ float* v112 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto22
  unsigned v113 = 1920;
  // pto: %pto22
  pto::Shape<1, 1, 1, 8, 128> v114 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto22
  pto::Stride<40960, 40960, 40960, 5120, 1> v115 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v116 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v112 + v113, v114, v115);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v116);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto23
  __gm__ float* v117 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto23
  unsigned v118 = 2048;
  // pto: %pto23
  pto::Shape<1, 1, 1, 8, 128> v119 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto23
  pto::Stride<40960, 40960, 40960, 5120, 1> v120 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto23
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v121 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v117 + v118, v119, v120);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v121);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto24
  __gm__ float* v122 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto24
  unsigned v123 = 2176;
  // pto: %pto24
  pto::Shape<1, 1, 1, 8, 128> v124 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto24
  pto::Stride<40960, 40960, 40960, 5120, 1> v125 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto24
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v126 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v122 + v123, v124, v125);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v126);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto25
  __gm__ float* v127 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto25
  unsigned v128 = 2304;
  // pto: %pto25
  pto::Shape<1, 1, 1, 8, 128> v129 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto25
  pto::Stride<40960, 40960, 40960, 5120, 1> v130 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto25
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v131 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v127 + v128, v129, v130);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v131);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto26
  __gm__ float* v132 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto26
  unsigned v133 = 2432;
  // pto: %pto26
  pto::Shape<1, 1, 1, 8, 128> v134 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto26
  pto::Stride<40960, 40960, 40960, 5120, 1> v135 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto26
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v136 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v132 + v133, v134, v135);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v136);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto27
  __gm__ float* v137 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto27
  unsigned v138 = 2560;
  // pto: %pto27
  pto::Shape<1, 1, 1, 8, 128> v139 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto27
  pto::Stride<40960, 40960, 40960, 5120, 1> v140 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto27
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v141 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v137 + v138, v139, v140);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v141);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto28
  __gm__ float* v142 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto28
  unsigned v143 = 2688;
  // pto: %pto28
  pto::Shape<1, 1, 1, 8, 128> v144 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto28
  pto::Stride<40960, 40960, 40960, 5120, 1> v145 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto28
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v146 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v142 + v143, v144, v145);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v146);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto29
  __gm__ float* v147 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto29
  unsigned v148 = 2816;
  // pto: %pto29
  pto::Shape<1, 1, 1, 8, 128> v149 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto29
  pto::Stride<40960, 40960, 40960, 5120, 1> v150 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto29
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v151 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v147 + v148, v149, v150);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v151);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto30
  __gm__ float* v152 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto30
  unsigned v153 = 2944;
  // pto: %pto30
  pto::Shape<1, 1, 1, 8, 128> v154 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto30
  pto::Stride<40960, 40960, 40960, 5120, 1> v155 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto30
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v156 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v152 + v153, v154, v155);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v156);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto31
  __gm__ float* v157 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto31
  unsigned v158 = 3072;
  // pto: %pto31
  pto::Shape<1, 1, 1, 8, 128> v159 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto31
  pto::Stride<40960, 40960, 40960, 5120, 1> v160 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto31
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v161 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v157 + v158, v159, v160);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v161);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto32
  __gm__ float* v162 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto32
  unsigned v163 = 3200;
  // pto: %pto32
  pto::Shape<1, 1, 1, 8, 128> v164 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto32
  pto::Stride<40960, 40960, 40960, 5120, 1> v165 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto32
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v166 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v162 + v163, v164, v165);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v166);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto33
  __gm__ float* v167 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto33
  unsigned v168 = 3328;
  // pto: %pto33
  pto::Shape<1, 1, 1, 8, 128> v169 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto33
  pto::Stride<40960, 40960, 40960, 5120, 1> v170 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto33
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v171 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v167 + v168, v169, v170);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v171);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto34
  __gm__ float* v172 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto34
  unsigned v173 = 3456;
  // pto: %pto34
  pto::Shape<1, 1, 1, 8, 128> v174 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto34
  pto::Stride<40960, 40960, 40960, 5120, 1> v175 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto34
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v176 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v172 + v173, v174, v175);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v176);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto35
  __gm__ float* v177 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto35
  unsigned v178 = 3584;
  // pto: %pto35
  pto::Shape<1, 1, 1, 8, 128> v179 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto35
  pto::Stride<40960, 40960, 40960, 5120, 1> v180 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto35
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v181 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v177 + v178, v179, v180);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v181);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto36
  __gm__ float* v182 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto36
  unsigned v183 = 3712;
  // pto: %pto36
  pto::Shape<1, 1, 1, 8, 128> v184 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto36
  pto::Stride<40960, 40960, 40960, 5120, 1> v185 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto36
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v186 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v182 + v183, v184, v185);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v186);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto37
  __gm__ float* v187 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto37
  unsigned v188 = 3840;
  // pto: %pto37
  pto::Shape<1, 1, 1, 8, 128> v189 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto37
  pto::Stride<40960, 40960, 40960, 5120, 1> v190 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto37
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v191 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v187 + v188, v189, v190);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v191);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto38
  __gm__ float* v192 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto38
  unsigned v193 = 3968;
  // pto: %pto38
  pto::Shape<1, 1, 1, 8, 128> v194 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto38
  pto::Stride<40960, 40960, 40960, 5120, 1> v195 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto38
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v196 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v192 + v193, v194, v195);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v196);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto39
  __gm__ float* v197 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto39
  unsigned v198 = 4096;
  // pto: %pto39
  pto::Shape<1, 1, 1, 8, 128> v199 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto39
  pto::Stride<40960, 40960, 40960, 5120, 1> v200 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto39
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v201 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v197 + v198, v199, v200);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v201);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto40
  __gm__ float* v202 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto40
  unsigned v203 = 4224;
  // pto: %pto40
  pto::Shape<1, 1, 1, 8, 128> v204 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto40
  pto::Stride<40960, 40960, 40960, 5120, 1> v205 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto40
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v206 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v202 + v203, v204, v205);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v206);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto41
  __gm__ float* v207 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto41
  unsigned v208 = 4352;
  // pto: %pto41
  pto::Shape<1, 1, 1, 8, 128> v209 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto41
  pto::Stride<40960, 40960, 40960, 5120, 1> v210 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto41
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v211 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v207 + v208, v209, v210);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v211);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto42
  __gm__ float* v212 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto42
  unsigned v213 = 4480;
  // pto: %pto42
  pto::Shape<1, 1, 1, 8, 128> v214 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto42
  pto::Stride<40960, 40960, 40960, 5120, 1> v215 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto42
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v216 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v212 + v213, v214, v215);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v216);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto43
  __gm__ float* v217 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto43
  unsigned v218 = 4608;
  // pto: %pto43
  pto::Shape<1, 1, 1, 8, 128> v219 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto43
  pto::Stride<40960, 40960, 40960, 5120, 1> v220 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto43
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v221 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v217 + v218, v219, v220);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v221);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto44
  __gm__ float* v222 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto44
  unsigned v223 = 4736;
  // pto: %pto44
  pto::Shape<1, 1, 1, 8, 128> v224 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto44
  pto::Stride<40960, 40960, 40960, 5120, 1> v225 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto44
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v226 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v222 + v223, v224, v225);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v226);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto45
  __gm__ float* v227 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto45
  unsigned v228 = 4864;
  // pto: %pto45
  pto::Shape<1, 1, 1, 8, 128> v229 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto45
  pto::Stride<40960, 40960, 40960, 5120, 1> v230 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto45
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v231 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v227 + v228, v229, v230);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v231);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  // pto: %pto46
  __gm__ float* v232 = PTOAS__GLOBAL_TENSOR_DATA(v23);
  // pto: %pto46
  unsigned v233 = 4992;
  // pto: %pto46
  pto::Shape<1, 1, 1, 8, 128> v234 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto46
  pto::Stride<40960, 40960, 40960, 5120, 1> v235 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto46
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v236 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v232 + v233, v234, v235);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v236);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TMUL(v32, v30, v30);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TADD(v34, v34, v32);
  pipe_barrier(PIPE_ALL);
  // pto: %pto47
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237;
  // pto: %pto47
  uint64_t v238 = (uint64_t) v6;
  TASSIGN(v237, v238);
  TROWSUM(v237, v34, v36);
  // pto: %pto48
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239;
  // pto: %pto48
  uint64_t v240 = (uint64_t) v5;
  TASSIGN(v239, v240);
  pipe_barrier(PIPE_V);
  TMULS(v239, v237, v12);
  // pto: %pto50
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241;
  // pto: %pto50
  uint64_t v242 = (uint64_t) v4;
  TASSIGN(v241, v242);
  pipe_barrier(PIPE_V);
  TADDS(v241, v239, v11);
  // pto: %pto52
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243;
  // pto: %pto52
  uint64_t v244 = (uint64_t) v3;
  TASSIGN(v243, v244);
  pipe_barrier(PIPE_V);
  TRSQRT(v243, v241);
  pipe_barrier(PIPE_ALL);
  // pto: %pto53
  const int64_t v245 = 1;
  // pto: %pto53
  const int64_t v246 = 1;
  // pto: %pto53
  const int64_t v247 = 1;
  // pto: %pto53
  int64_t v248 = v14 * v15;
  // pto: %pto53
  int64_t v249 = v247 * v248;
  // pto: %pto53
  pto::Shape<1, 1, 1, -1, -1> v250 = pto::Shape<1, 1, 1, -1, -1>(v245, v246, v247, v14, v15);
  // pto: %pto53
  pto::Stride<-1, -1, -1, -1, -1> v251 = pto::Stride<-1, -1, -1, -1, -1>(v246 * v249, v249, v248, v15, v13);
  // pto: %pto53
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v252 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v250, v251);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v41);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto55
  __gm__ float* v253 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto55
  pto::Shape<1, 1, 1, 8, 128> v254 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto55
  pto::Stride<40960, 40960, 40960, 5120, 1> v255 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto55
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v256 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v253, v254, v255);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v256, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v46);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto57
  __gm__ float* v257 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto57
  unsigned v258 = 128;
  // pto: %pto57
  pto::Shape<1, 1, 1, 8, 128> v259 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto57
  pto::Stride<40960, 40960, 40960, 5120, 1> v260 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto57
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v261 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v257 + v258, v259, v260);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  TSTORE(v261, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v51);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto59
  __gm__ float* v262 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto59
  unsigned v263 = 256;
  // pto: %pto59
  pto::Shape<1, 1, 1, 8, 128> v264 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto59
  pto::Stride<40960, 40960, 40960, 5120, 1> v265 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto59
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v266 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v262 + v263, v264, v265);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  TSTORE(v266, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v56);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto61
  __gm__ float* v267 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto61
  unsigned v268 = 384;
  // pto: %pto61
  pto::Shape<1, 1, 1, 8, 128> v269 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto61
  pto::Stride<40960, 40960, 40960, 5120, 1> v270 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto61
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v271 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v267 + v268, v269, v270);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  TSTORE(v271, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v61);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto63
  __gm__ float* v272 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto63
  unsigned v273 = 512;
  // pto: %pto63
  pto::Shape<1, 1, 1, 8, 128> v274 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto63
  pto::Stride<40960, 40960, 40960, 5120, 1> v275 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto63
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v276 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v272 + v273, v274, v275);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  TSTORE(v276, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v66);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto65
  __gm__ float* v277 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto65
  unsigned v278 = 640;
  // pto: %pto65
  pto::Shape<1, 1, 1, 8, 128> v279 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto65
  pto::Stride<40960, 40960, 40960, 5120, 1> v280 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto65
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v281 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v277 + v278, v279, v280);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
  TSTORE(v281, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v71);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto67
  __gm__ float* v282 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto67
  unsigned v283 = 768;
  // pto: %pto67
  pto::Shape<1, 1, 1, 8, 128> v284 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto67
  pto::Stride<40960, 40960, 40960, 5120, 1> v285 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto67
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v286 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v282 + v283, v284, v285);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  TSTORE(v286, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v76);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto69
  __gm__ float* v287 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto69
  unsigned v288 = 896;
  // pto: %pto69
  pto::Shape<1, 1, 1, 8, 128> v289 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto69
  pto::Stride<40960, 40960, 40960, 5120, 1> v290 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto69
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v291 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v287 + v288, v289, v290);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
  TSTORE(v291, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v81);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto71
  __gm__ float* v292 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto71
  unsigned v293 = 1024;
  // pto: %pto71
  pto::Shape<1, 1, 1, 8, 128> v294 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto71
  pto::Stride<40960, 40960, 40960, 5120, 1> v295 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto71
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v296 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v292 + v293, v294, v295);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v296, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v86);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto73
  __gm__ float* v297 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto73
  unsigned v298 = 1152;
  // pto: %pto73
  pto::Shape<1, 1, 1, 8, 128> v299 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto73
  pto::Stride<40960, 40960, 40960, 5120, 1> v300 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto73
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v301 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v297 + v298, v299, v300);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v301, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v91);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto75
  __gm__ float* v302 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto75
  unsigned v303 = 1280;
  // pto: %pto75
  pto::Shape<1, 1, 1, 8, 128> v304 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto75
  pto::Stride<40960, 40960, 40960, 5120, 1> v305 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto75
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v306 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v302 + v303, v304, v305);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v306, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v96);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto77
  __gm__ float* v307 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto77
  unsigned v308 = 1408;
  // pto: %pto77
  pto::Shape<1, 1, 1, 8, 128> v309 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto77
  pto::Stride<40960, 40960, 40960, 5120, 1> v310 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto77
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v311 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v307 + v308, v309, v310);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v311, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v101);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto79
  __gm__ float* v312 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto79
  unsigned v313 = 1536;
  // pto: %pto79
  pto::Shape<1, 1, 1, 8, 128> v314 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto79
  pto::Stride<40960, 40960, 40960, 5120, 1> v315 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto79
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v316 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v312 + v313, v314, v315);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v316, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v106);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto81
  __gm__ float* v317 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto81
  unsigned v318 = 1664;
  // pto: %pto81
  pto::Shape<1, 1, 1, 8, 128> v319 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto81
  pto::Stride<40960, 40960, 40960, 5120, 1> v320 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto81
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v321 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v317 + v318, v319, v320);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v321, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v111);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto83
  __gm__ float* v322 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto83
  unsigned v323 = 1792;
  // pto: %pto83
  pto::Shape<1, 1, 1, 8, 128> v324 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto83
  pto::Stride<40960, 40960, 40960, 5120, 1> v325 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto83
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v326 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v322 + v323, v324, v325);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v326, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v116);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto85
  __gm__ float* v327 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto85
  unsigned v328 = 1920;
  // pto: %pto85
  pto::Shape<1, 1, 1, 8, 128> v329 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto85
  pto::Stride<40960, 40960, 40960, 5120, 1> v330 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto85
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v331 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v327 + v328, v329, v330);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v331, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v121);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto87
  __gm__ float* v332 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto87
  unsigned v333 = 2048;
  // pto: %pto87
  pto::Shape<1, 1, 1, 8, 128> v334 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto87
  pto::Stride<40960, 40960, 40960, 5120, 1> v335 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto87
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v336 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v332 + v333, v334, v335);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v336, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v126);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto89
  __gm__ float* v337 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto89
  unsigned v338 = 2176;
  // pto: %pto89
  pto::Shape<1, 1, 1, 8, 128> v339 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto89
  pto::Stride<40960, 40960, 40960, 5120, 1> v340 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto89
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v341 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v337 + v338, v339, v340);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v341, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v131);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto91
  __gm__ float* v342 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto91
  unsigned v343 = 2304;
  // pto: %pto91
  pto::Shape<1, 1, 1, 8, 128> v344 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto91
  pto::Stride<40960, 40960, 40960, 5120, 1> v345 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto91
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v346 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v342 + v343, v344, v345);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v346, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v136);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto93
  __gm__ float* v347 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto93
  unsigned v348 = 2432;
  // pto: %pto93
  pto::Shape<1, 1, 1, 8, 128> v349 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto93
  pto::Stride<40960, 40960, 40960, 5120, 1> v350 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto93
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v351 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v347 + v348, v349, v350);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v351, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v141);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto95
  __gm__ float* v352 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto95
  unsigned v353 = 2560;
  // pto: %pto95
  pto::Shape<1, 1, 1, 8, 128> v354 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto95
  pto::Stride<40960, 40960, 40960, 5120, 1> v355 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto95
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v356 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v352 + v353, v354, v355);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v356, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v146);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto97
  __gm__ float* v357 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto97
  unsigned v358 = 2688;
  // pto: %pto97
  pto::Shape<1, 1, 1, 8, 128> v359 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto97
  pto::Stride<40960, 40960, 40960, 5120, 1> v360 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto97
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v361 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v357 + v358, v359, v360);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v361, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v151);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto99
  __gm__ float* v362 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto99
  unsigned v363 = 2816;
  // pto: %pto99
  pto::Shape<1, 1, 1, 8, 128> v364 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto99
  pto::Stride<40960, 40960, 40960, 5120, 1> v365 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto99
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v366 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v362 + v363, v364, v365);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v366, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v156);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto101
  __gm__ float* v367 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto101
  unsigned v368 = 2944;
  // pto: %pto101
  pto::Shape<1, 1, 1, 8, 128> v369 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto101
  pto::Stride<40960, 40960, 40960, 5120, 1> v370 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto101
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v371 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v367 + v368, v369, v370);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v371, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v161);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto103
  __gm__ float* v372 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto103
  unsigned v373 = 3072;
  // pto: %pto103
  pto::Shape<1, 1, 1, 8, 128> v374 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto103
  pto::Stride<40960, 40960, 40960, 5120, 1> v375 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto103
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v376 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v372 + v373, v374, v375);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v376, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v166);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto105
  __gm__ float* v377 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto105
  unsigned v378 = 3200;
  // pto: %pto105
  pto::Shape<1, 1, 1, 8, 128> v379 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto105
  pto::Stride<40960, 40960, 40960, 5120, 1> v380 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto105
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v381 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v377 + v378, v379, v380);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v381, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v171);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto107
  __gm__ float* v382 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto107
  unsigned v383 = 3328;
  // pto: %pto107
  pto::Shape<1, 1, 1, 8, 128> v384 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto107
  pto::Stride<40960, 40960, 40960, 5120, 1> v385 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto107
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v386 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v382 + v383, v384, v385);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v386, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v176);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto109
  __gm__ float* v387 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto109
  unsigned v388 = 3456;
  // pto: %pto109
  pto::Shape<1, 1, 1, 8, 128> v389 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto109
  pto::Stride<40960, 40960, 40960, 5120, 1> v390 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto109
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v391 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v387 + v388, v389, v390);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v391, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v181);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto111
  __gm__ float* v392 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto111
  unsigned v393 = 3584;
  // pto: %pto111
  pto::Shape<1, 1, 1, 8, 128> v394 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto111
  pto::Stride<40960, 40960, 40960, 5120, 1> v395 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto111
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v396 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v392 + v393, v394, v395);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v396, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v186);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto113
  __gm__ float* v397 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto113
  unsigned v398 = 3712;
  // pto: %pto113
  pto::Shape<1, 1, 1, 8, 128> v399 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto113
  pto::Stride<40960, 40960, 40960, 5120, 1> v400 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto113
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v401 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v397 + v398, v399, v400);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v401, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v191);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto115
  __gm__ float* v402 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto115
  unsigned v403 = 3840;
  // pto: %pto115
  pto::Shape<1, 1, 1, 8, 128> v404 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto115
  pto::Stride<40960, 40960, 40960, 5120, 1> v405 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto115
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v406 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v402 + v403, v404, v405);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v406, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v196);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto117
  __gm__ float* v407 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto117
  unsigned v408 = 3968;
  // pto: %pto117
  pto::Shape<1, 1, 1, 8, 128> v409 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto117
  pto::Stride<40960, 40960, 40960, 5120, 1> v410 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto117
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v411 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v407 + v408, v409, v410);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v411, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v201);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto119
  __gm__ float* v412 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto119
  unsigned v413 = 4096;
  // pto: %pto119
  pto::Shape<1, 1, 1, 8, 128> v414 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto119
  pto::Stride<40960, 40960, 40960, 5120, 1> v415 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto119
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v416 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v412 + v413, v414, v415);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v416, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v206);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto121
  __gm__ float* v417 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto121
  unsigned v418 = 4224;
  // pto: %pto121
  pto::Shape<1, 1, 1, 8, 128> v419 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto121
  pto::Stride<40960, 40960, 40960, 5120, 1> v420 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto121
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v421 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v417 + v418, v419, v420);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v421, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v211);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto123
  __gm__ float* v422 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto123
  unsigned v423 = 4352;
  // pto: %pto123
  pto::Shape<1, 1, 1, 8, 128> v424 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto123
  pto::Stride<40960, 40960, 40960, 5120, 1> v425 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto123
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v426 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v422 + v423, v424, v425);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v426, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v216);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto125
  __gm__ float* v427 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto125
  unsigned v428 = 4480;
  // pto: %pto125
  pto::Shape<1, 1, 1, 8, 128> v429 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto125
  pto::Stride<40960, 40960, 40960, 5120, 1> v430 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto125
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v431 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v427 + v428, v429, v430);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v431, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v221);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto127
  __gm__ float* v432 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto127
  unsigned v433 = 4608;
  // pto: %pto127
  pto::Shape<1, 1, 1, 8, 128> v434 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto127
  pto::Stride<40960, 40960, 40960, 5120, 1> v435 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto127
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v436 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v432 + v433, v434, v435);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v436, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v226);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto129
  __gm__ float* v437 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto129
  unsigned v438 = 4736;
  // pto: %pto129
  pto::Shape<1, 1, 1, 8, 128> v439 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto129
  pto::Stride<40960, 40960, 40960, 5120, 1> v440 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto129
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v441 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v437 + v438, v439, v440);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v441, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v231);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto131
  __gm__ float* v442 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto131
  unsigned v443 = 4864;
  // pto: %pto131
  pto::Shape<1, 1, 1, 8, 128> v444 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto131
  pto::Stride<40960, 40960, 40960, 5120, 1> v445 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto131
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v446 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v442 + v443, v444, v445);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v446, v36);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v236);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TROWEXPANDMUL(v36, v30, v243);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto133
  __gm__ float* v447 = PTOAS__GLOBAL_TENSOR_DATA(v252);
  // pto: %pto133
  unsigned v448 = 4992;
  // pto: %pto133
  pto::Shape<1, 1, 1, 8, 128> v449 = pto::Shape<1, 1, 1, 8, 128>();
  // pto: %pto133
  pto::Stride<40960, 40960, 40960, 5120, 1> v450 = pto::Stride<40960, 40960, 40960, 5120, 1>();
  // pto: %pto133
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND> v451 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<40960, 40960, 40960, 5120, 1>, pto::Layout::ND>(v447 + v448, v449, v450);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v451, v36);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}