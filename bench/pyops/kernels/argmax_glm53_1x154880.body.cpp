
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

static __aicore__ void glm53_argmax_154880(__gm__ float* v1, __gm__ int32_t* v2) {
  using T = float;
  const int64_t v3 = 128768;
  const int64_t v4 = 128512;
  const int64_t v5 = 128256;
  const int64_t v6 = 128000;
  const int64_t v7 = 127744;
  const int64_t v8 = 127488;
  const int64_t v9 = 127232;
  const int64_t v10 = 126976;
  const int64_t v11 = 126720;
  const int64_t v12 = 126464;
  const int64_t v13 = 126208;
  const int64_t v14 = 125952;
  const int64_t v15 = 125696;
  const int64_t v16 = 125440;
  const int64_t v17 = 125184;
  const int64_t v18 = 124928;
  const int64_t v19 = 124672;
  const int64_t v20 = 124416;
  const int64_t v21 = 124160;
  const int64_t v22 = 123904;
  const int64_t v23 = 61952;
  const int64_t v24 = 129024;
  const int64_t v25 = 0;
  const int32_t v26 = 139392;
  const int32_t v27 = 123904;
  const int32_t v28 = 108416;
  const int32_t v29 = 92928;
  const int32_t v30 = 77440;
  const int32_t v31 = 61952;
  const int32_t v32 = 46464;
  const int32_t v33 = 30976;
  const int32_t v34 = 15488;
  const int32_t v35 = 0;
  const float v36 = -3.39999995E+38f;
  const int64_t v37 = 0;
  // pto: %c1
  const int64_t v38 = 1;
  // pto: %c154880
  const int64_t v39 = 154880;
  // pto: %pto0
  const int64_t v40 = 1;
  // pto: %pto0
  const int64_t v41 = 1;
  // pto: %pto0
  const int64_t v42 = 1;
  // pto: %pto0
  int64_t v43 = v38 * v39;
  // pto: %pto0
  int64_t v44 = v42 * v43;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v45 = pto::Shape<1, 1, 1, -1, -1>(v40, v41, v42, v38, v39);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v46 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v44, v44, v43, v39, v38);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v47 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v45, v46);
  // pto: %pto1
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48;
  // pto: %pto1
  uint64_t v49 = (uint64_t) v24;
  TASSIGN(v48, v49);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 15488, BLayout::RowMajor, 1, 15488, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v50;
  // pto: %pto2
  uint64_t v51 = (uint64_t) v23;
  TASSIGN(v50, v51);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 15488, BLayout::RowMajor, 1, 15488, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v52;
  // pto: %pto3
  uint64_t v53 = (uint64_t) v25;
  TASSIGN(v52, v53);
  // pto: %pto4
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v54;
  // pto: %pto4
  uint64_t v55 = (uint64_t) v22;
  TASSIGN(v54, v55);
  // pto: %pto5
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v56;
  // pto: %pto5
  uint64_t v57 = (uint64_t) v21;
  TASSIGN(v56, v57);
  // pto: %pto6
  __gm__ float* v58 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto6
  pto::Shape<1, 1, 1, 1, 15488> v59 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto6
  pto::Stride<154880, 154880, 154880, 154880, 1> v60 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v58, v59, v60);
  TLOAD(v50, v61);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v54, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v56, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto7
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v62;
  // pto: %pto7
  uint64_t v63 = (uint64_t) v20;
  TASSIGN(v62, v63);
  // pto: %pto8
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v64;
  // pto: %pto8
  uint64_t v65 = (uint64_t) v19;
  TASSIGN(v64, v65);
  // pto: %pto9
  __gm__ float* v66 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto9
  unsigned v67 = 15488;
  // pto: %pto9
  pto::Shape<1, 1, 1, 1, 15488> v68 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto9
  pto::Stride<154880, 154880, 154880, 154880, 1> v69 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v70 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v66 + v67, v68, v69);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v50, v70);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TROWARGMAX(v62, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v64, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto10
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
  // pto: %pto10
  uint64_t v72 = (uint64_t) v18;
  TASSIGN(v71, v72);
  // pto: %pto11
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
  // pto: %pto11
  uint64_t v74 = (uint64_t) v17;
  TASSIGN(v73, v74);
  // pto: %pto12
  __gm__ float* v75 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto12
  unsigned v76 = 30976;
  // pto: %pto12
  pto::Shape<1, 1, 1, 1, 15488> v77 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto12
  pto::Stride<154880, 154880, 154880, 154880, 1> v78 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v79 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v75 + v76, v77, v78);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v50, v79);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TROWARGMAX(v71, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v73, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto13
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v80;
  // pto: %pto13
  uint64_t v81 = (uint64_t) v16;
  TASSIGN(v80, v81);
  // pto: %pto14
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v82;
  // pto: %pto14
  uint64_t v83 = (uint64_t) v15;
  TASSIGN(v82, v83);
  // pto: %pto15
  __gm__ float* v84 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto15
  unsigned v85 = 46464;
  // pto: %pto15
  pto::Shape<1, 1, 1, 1, 15488> v86 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto15
  pto::Stride<154880, 154880, 154880, 154880, 1> v87 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v88 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v84 + v85, v86, v87);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v50, v88);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TROWARGMAX(v80, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v82, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto16
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v89;
  // pto: %pto16
  uint64_t v90 = (uint64_t) v14;
  TASSIGN(v89, v90);
  // pto: %pto17
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v91;
  // pto: %pto17
  uint64_t v92 = (uint64_t) v13;
  TASSIGN(v91, v92);
  // pto: %pto18
  __gm__ float* v93 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto18
  unsigned v94 = 61952;
  // pto: %pto18
  pto::Shape<1, 1, 1, 1, 15488> v95 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto18
  pto::Stride<154880, 154880, 154880, 154880, 1> v96 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v97 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v93 + v94, v95, v96);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v50, v97);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TROWARGMAX(v89, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v91, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto19
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v98;
  // pto: %pto19
  uint64_t v99 = (uint64_t) v12;
  TASSIGN(v98, v99);
  // pto: %pto20
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v100;
  // pto: %pto20
  uint64_t v101 = (uint64_t) v11;
  TASSIGN(v100, v101);
  // pto: %pto21
  __gm__ float* v102 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto21
  unsigned v103 = 77440;
  // pto: %pto21
  pto::Shape<1, 1, 1, 1, 15488> v104 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto21
  pto::Stride<154880, 154880, 154880, 154880, 1> v105 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v106 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v102 + v103, v104, v105);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v50, v106);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TROWARGMAX(v98, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v100, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto22
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v107;
  // pto: %pto22
  uint64_t v108 = (uint64_t) v10;
  TASSIGN(v107, v108);
  // pto: %pto23
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v109;
  // pto: %pto23
  uint64_t v110 = (uint64_t) v9;
  TASSIGN(v109, v110);
  // pto: %pto24
  __gm__ float* v111 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto24
  unsigned v112 = 92928;
  // pto: %pto24
  pto::Shape<1, 1, 1, 1, 15488> v113 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto24
  pto::Stride<154880, 154880, 154880, 154880, 1> v114 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto24
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v115 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v111 + v112, v113, v114);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v50, v115);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TROWARGMAX(v107, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v109, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto25
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v116;
  // pto: %pto25
  uint64_t v117 = (uint64_t) v8;
  TASSIGN(v116, v117);
  // pto: %pto26
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v118;
  // pto: %pto26
  uint64_t v119 = (uint64_t) v7;
  TASSIGN(v118, v119);
  // pto: %pto27
  __gm__ float* v120 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto27
  unsigned v121 = 108416;
  // pto: %pto27
  pto::Shape<1, 1, 1, 1, 15488> v122 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto27
  pto::Stride<154880, 154880, 154880, 154880, 1> v123 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto27
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v124 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v120 + v121, v122, v123);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v50, v124);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  TROWARGMAX(v116, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v118, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  // pto: %pto28
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v125;
  // pto: %pto28
  uint64_t v126 = (uint64_t) v6;
  TASSIGN(v125, v126);
  // pto: %pto29
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v127;
  // pto: %pto29
  uint64_t v128 = (uint64_t) v5;
  TASSIGN(v127, v128);
  // pto: %pto30
  __gm__ float* v129 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto30
  unsigned v130 = 123904;
  // pto: %pto30
  pto::Shape<1, 1, 1, 1, 15488> v131 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto30
  pto::Stride<154880, 154880, 154880, 154880, 1> v132 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto30
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v133 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v129 + v130, v131, v132);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TLOAD(v50, v133);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v125, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v127, v50, v52);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto31
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v134;
  // pto: %pto31
  uint64_t v135 = (uint64_t) v4;
  TASSIGN(v134, v135);
  // pto: %pto32
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v136;
  // pto: %pto32
  uint64_t v137 = (uint64_t) v3;
  TASSIGN(v136, v137);
  // pto: %pto33
  __gm__ float* v138 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto33
  unsigned v139 = 139392;
  // pto: %pto33
  pto::Shape<1, 1, 1, 1, 15488> v140 = pto::Shape<1, 1, 1, 1, 15488>();
  // pto: %pto33
  pto::Stride<154880, 154880, 154880, 154880, 1> v141 = pto::Stride<154880, 154880, 154880, 154880, 1>();
  // pto: %pto33
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND> v142 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 15488>, pto::Stride<154880, 154880, 154880, 154880, 1>, pto::Layout::ND>(v138 + v139, v140, v141);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v50, v142);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v134, v50, v52);
  pipe_barrier(PIPE_V);
  TROWMAX(v136, v50, v52);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto38
  float v143 = v56.GetValue(v37);
  // pto: %pto39
  int32_t v144 = v54.GetValue(v37);
  // pto: %pto40
  bool v145 = v143 != v143 || v36 != v36;
  // pto: %pto40
  bool v146 = (v143 == v143 && v36 == v36) && v143 > v36;
  // pto: %pto43
  float v147 = v146 ? v143 : v36;
  // pto: %pto44
  int32_t v148 = v146 ? v144 : v35;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto45
  float v149 = v64.GetValue(v37);
  // pto: %pto46
  int32_t v150 = v62.GetValue(v37);
  // pto: %pto47
  bool v151 = v149 != v149 || v147 != v147;
  // pto: %pto47
  bool v152 = (v149 == v149 && v147 == v147) && v149 > v147;
  // pto: %pto50
  float v153 = v152 ? v149 : v147;
  // pto: %pto49, %pto51
  int32_t v154 = v152 ? (int32_t) ((uint32_t) v150 + (uint32_t) v34) : v148;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto52
  float v155 = v73.GetValue(v37);
  // pto: %pto53
  int32_t v156 = v71.GetValue(v37);
  // pto: %pto54
  bool v157 = v155 != v155 || v153 != v153;
  // pto: %pto54
  bool v158 = (v155 == v155 && v153 == v153) && v155 > v153;
  // pto: %pto57
  float v159 = v158 ? v155 : v153;
  // pto: %pto56, %pto58
  int32_t v160 = v158 ? (int32_t) ((uint32_t) v156 + (uint32_t) v33) : v154;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto59
  float v161 = v82.GetValue(v37);
  // pto: %pto60
  int32_t v162 = v80.GetValue(v37);
  // pto: %pto61
  bool v163 = v161 != v161 || v159 != v159;
  // pto: %pto61
  bool v164 = (v161 == v161 && v159 == v159) && v161 > v159;
  // pto: %pto64
  float v165 = v164 ? v161 : v159;
  // pto: %pto63, %pto65
  int32_t v166 = v164 ? (int32_t) ((uint32_t) v162 + (uint32_t) v32) : v160;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto66
  float v167 = v91.GetValue(v37);
  // pto: %pto67
  int32_t v168 = v89.GetValue(v37);
  // pto: %pto68
  bool v169 = v167 != v167 || v165 != v165;
  // pto: %pto68
  bool v170 = (v167 == v167 && v165 == v165) && v167 > v165;
  // pto: %pto71
  float v171 = v170 ? v167 : v165;
  // pto: %pto70, %pto72
  int32_t v172 = v170 ? (int32_t) ((uint32_t) v168 + (uint32_t) v31) : v166;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto73
  float v173 = v100.GetValue(v37);
  // pto: %pto74
  int32_t v174 = v98.GetValue(v37);
  // pto: %pto75
  bool v175 = v173 != v173 || v171 != v171;
  // pto: %pto75
  bool v176 = (v173 == v173 && v171 == v171) && v173 > v171;
  // pto: %pto78
  float v177 = v176 ? v173 : v171;
  // pto: %pto77, %pto79
  int32_t v178 = v176 ? (int32_t) ((uint32_t) v174 + (uint32_t) v30) : v172;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto80
  float v179 = v109.GetValue(v37);
  // pto: %pto81
  int32_t v180 = v107.GetValue(v37);
  // pto: %pto82
  bool v181 = v179 != v179 || v177 != v177;
  // pto: %pto82
  bool v182 = (v179 == v179 && v177 == v177) && v179 > v177;
  // pto: %pto85
  float v183 = v182 ? v179 : v177;
  // pto: %pto84, %pto86
  int32_t v184 = v182 ? (int32_t) ((uint32_t) v180 + (uint32_t) v29) : v178;
  pipe_barrier(PIPE_ALL);
  // pto: %pto87
  float v185 = v118.GetValue(v37);
  // pto: %pto88
  int32_t v186 = v116.GetValue(v37);
  // pto: %pto89
  bool v187 = v185 != v185 || v183 != v183;
  // pto: %pto89
  bool v188 = (v185 == v185 && v183 == v183) && v185 > v183;
  // pto: %pto92
  float v189 = v188 ? v185 : v183;
  // pto: %pto91, %pto93
  int32_t v190 = v188 ? (int32_t) ((uint32_t) v186 + (uint32_t) v28) : v184;
  pipe_barrier(PIPE_ALL);
  // pto: %pto94
  float v191 = v127.GetValue(v37);
  // pto: %pto95
  int32_t v192 = v125.GetValue(v37);
  // pto: %pto96
  bool v193 = v191 != v191 || v189 != v189;
  // pto: %pto96
  bool v194 = (v191 == v191 && v189 == v189) && v191 > v189;
  // pto: %pto99
  float v195 = v194 ? v191 : v189;
  // pto: %pto98, %pto100
  int32_t v196 = v194 ? (int32_t) ((uint32_t) v192 + (uint32_t) v27) : v190;
  pipe_barrier(PIPE_ALL);
  // pto: %pto101
  float v197 = v136.GetValue(v37);
  // pto: %pto102
  int32_t v198 = v134.GetValue(v37);
  // pto: %pto103
  bool v199 = v197 != v197 || v195 != v195;
  // pto: %pto103, %pto105, %pto107
  int32_t v200 = (v197 == v197 && v195 == v195) && v197 > v195 ? (int32_t) ((uint32_t) v198 + (uint32_t) v26) : v196;
  // pto: %pto108
  int64_t v201 = (int64_t) v200;
  v48.SetValue(v201, v25);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  // pto: %pto110
  const int64_t v202 = 1;
  // pto: %pto110
  const int64_t v203 = 1;
  // pto: %pto110
  const int64_t v204 = 1;
  // pto: %pto110
  int64_t v205 = v38 * v38;
  // pto: %pto110
  int64_t v206 = v204 * v205;
  // pto: %pto110
  pto::Shape<1, 1, 1, -1, -1> v207 = pto::Shape<1, 1, 1, -1, -1>(v202, v203, v204, v38, v38);
  // pto: %pto110
  pto::Stride<-1, -1, -1, -1, -1> v208 = pto::Stride<-1, -1, -1, -1, -1>(v203 * v206, v206, v205, v38, v38);
  // pto: %pto110
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v209 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v207, v208);
  // pto: %pto111
  __gm__ int32_t* v210 = PTOAS__GLOBAL_TENSOR_DATA(v209);
  // pto: %pto111
  pto::Shape<1, 1, 1, 1, 1> v211 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto111
  pto::Stride<1, 1, 1, 1, 1> v212 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto111
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v213 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v210, v211, v212);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  TSTORE(v213, v48);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}