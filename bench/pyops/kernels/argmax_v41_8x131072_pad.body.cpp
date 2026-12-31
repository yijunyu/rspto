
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

static __aicore__ void bm_argmax_8_131072(__gm__ float* v1, __gm__ int32_t* v2) {
  using T = float;
  const int64_t v3 = 71168;
  const int64_t v4 = 70912;
  const int64_t v5 = 71424;
  const int64_t v6 = 70400;
  const int64_t v7 = 70144;
  const int64_t v8 = 70656;
  const int64_t v9 = 69632;
  const int64_t v10 = 69376;
  const int64_t v11 = 69888;
  const int64_t v12 = 68864;
  const int64_t v13 = 68608;
  const int64_t v14 = 69120;
  const int64_t v15 = 68096;
  const int64_t v16 = 67840;
  const int64_t v17 = 68352;
  const int64_t v18 = 67328;
  const int64_t v19 = 67072;
  const int64_t v20 = 67584;
  const int64_t v21 = 66560;
  const int64_t v22 = 66304;
  const int64_t v23 = 66816;
  const int64_t v24 = 65792;
  const int64_t v25 = 65536;
  const int64_t v26 = 66048;
  const int64_t v27 = 32768;
  const int64_t v28 = 0;
  const int32_t v29 = 122880;
  const int32_t v30 = 114688;
  const int32_t v31 = 106496;
  const int32_t v32 = 98304;
  const int32_t v33 = 90112;
  const int32_t v34 = 81920;
  const int32_t v35 = 73728;
  const int32_t v36 = 65536;
  const int32_t v37 = 57344;
  const int32_t v38 = 49152;
  const int32_t v39 = 40960;
  const int32_t v40 = 32768;
  const int32_t v41 = 24576;
  const int32_t v42 = 16384;
  const int32_t v43 = 8192;
  const int32_t v44 = 0;
  const float v45 = -3.39999995E+38f;
  const int64_t v46 = 0;
  // pto: %c1
  const int64_t v47 = 1;
  // pto: %c8
  const int64_t v48 = 8;
  // pto: %c131072
  const int64_t v49 = 131072;
  // pto: %pto0
  const int64_t v50 = 1;
  // pto: %pto0
  const int64_t v51 = 1;
  // pto: %pto0
  const int64_t v52 = 1;
  // pto: %pto0
  int64_t v53 = v48 * v49;
  // pto: %pto0
  int64_t v54 = v52 * v53;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v55 = pto::Shape<1, 1, 1, -1, -1>(v50, v51, v52, v48, v49);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v56 = pto::Stride<-1, -1, -1, -1, -1>(v51 * v54, v54, v53, v49, v47);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v57 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v55, v56);
  // pto: %pto1
  const int64_t v58 = 1;
  // pto: %pto1
  const int64_t v59 = 1;
  // pto: %pto1
  const int64_t v60 = 1;
  // pto: %pto1
  int64_t v61 = v48 * v47;
  // pto: %pto1
  int64_t v62 = v60 * v61;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v63 = pto::Shape<1, 1, 1, -1, -1>(v58, v59, v60, v48, v47);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v64 = pto::Stride<-1, -1, -1, -1, -1>(v59 * v62, v62, v61, v47, v47);
  // pto: %pto1
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v65 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v63, v64);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66;
  // pto: %pto2
  uint64_t v67 = (uint64_t) v27;
  TASSIGN(v66, v67);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 8192, BLayout::RowMajor, 1, 8192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
  // pto: %pto3
  uint64_t v69 = (uint64_t) v28;
  TASSIGN(v68, v69);
  // pto: %pto4
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v70;
  // pto: %pto4
  uint64_t v71 = (uint64_t) v26;
  TASSIGN(v70, v71);
  // pto: %pto5
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72;
  // pto: %pto5
  uint64_t v73 = (uint64_t) v25;
  TASSIGN(v72, v73);
  // pto: %pto6
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
  // pto: %pto6
  uint64_t v75 = (uint64_t) v24;
  TASSIGN(v74, v75);
  // pto: %pto10
  __gm__ float* v76 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 8192> v77 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto10
  pto::Stride<131072, 131072, 131072, 131072, 1> v78 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v79 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v76, v77, v78);
  TLOAD(v66, v79);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto11
  float v80 = v74.GetValue(v46);
  // pto: %pto12
  int32_t v81 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto13
  bool v82 = v80 != v80 || v45 != v45;
  // pto: %pto13
  bool v83 = (v80 == v80 && v45 == v45) && v80 > v45;
  // pto: %pto16
  float v84 = v83 ? v80 : v45;
  // pto: %pto17
  int32_t v85 = v83 ? v81 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto18
  __gm__ float* v86 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto18
  unsigned v87 = 8192;
  // pto: %pto18
  pto::Shape<1, 1, 1, 1, 8192> v88 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto18
  pto::Stride<131072, 131072, 131072, 131072, 1> v89 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v90 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v86 + v87, v88, v89);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v90);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto19
  float v91 = v74.GetValue(v46);
  // pto: %pto20
  int32_t v92 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID1);
  // pto: %pto21
  bool v93 = v91 != v91 || v84 != v84;
  // pto: %pto21
  bool v94 = (v91 == v91 && v84 == v84) && v91 > v84;
  // pto: %pto24
  float v95 = v94 ? v91 : v84;
  // pto: %pto23, %pto25
  int32_t v96 = v94 ? (int32_t) ((uint32_t) v92 + (uint32_t) v43) : v85;
  pipe_barrier(PIPE_ALL);
  // pto: %pto26
  __gm__ float* v97 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto26
  unsigned v98 = 16384;
  // pto: %pto26
  pto::Shape<1, 1, 1, 1, 8192> v99 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto26
  pto::Stride<131072, 131072, 131072, 131072, 1> v100 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto26
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v97 + v98, v99, v100);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v66, v101);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto27
  float v102 = v74.GetValue(v46);
  // pto: %pto28
  int32_t v103 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID2);
  // pto: %pto29
  bool v104 = v102 != v102 || v95 != v95;
  // pto: %pto29
  bool v105 = (v102 == v102 && v95 == v95) && v102 > v95;
  // pto: %pto32
  float v106 = v105 ? v102 : v95;
  // pto: %pto31, %pto33
  int32_t v107 = v105 ? (int32_t) ((uint32_t) v103 + (uint32_t) v42) : v96;
  pipe_barrier(PIPE_ALL);
  // pto: %pto34
  __gm__ float* v108 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto34
  unsigned v109 = 24576;
  // pto: %pto34
  pto::Shape<1, 1, 1, 1, 8192> v110 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto34
  pto::Stride<131072, 131072, 131072, 131072, 1> v111 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto34
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v112 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v108 + v109, v110, v111);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v66, v112);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto35
  float v113 = v74.GetValue(v46);
  // pto: %pto36
  int32_t v114 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID3);
  // pto: %pto37
  bool v115 = v113 != v113 || v106 != v106;
  // pto: %pto37
  bool v116 = (v113 == v113 && v106 == v106) && v113 > v106;
  // pto: %pto40
  float v117 = v116 ? v113 : v106;
  // pto: %pto39, %pto41
  int32_t v118 = v116 ? (int32_t) ((uint32_t) v114 + (uint32_t) v41) : v107;
  pipe_barrier(PIPE_ALL);
  // pto: %pto42
  __gm__ float* v119 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto42
  unsigned v120 = 32768;
  // pto: %pto42
  pto::Shape<1, 1, 1, 1, 8192> v121 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto42
  pto::Stride<131072, 131072, 131072, 131072, 1> v122 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto42
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v123 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v119 + v120, v121, v122);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v66, v123);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto43
  float v124 = v74.GetValue(v46);
  // pto: %pto44
  int32_t v125 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID4);
  // pto: %pto45
  bool v126 = v124 != v124 || v117 != v117;
  // pto: %pto45
  bool v127 = (v124 == v124 && v117 == v117) && v124 > v117;
  // pto: %pto48
  float v128 = v127 ? v124 : v117;
  // pto: %pto47, %pto49
  int32_t v129 = v127 ? (int32_t) ((uint32_t) v125 + (uint32_t) v40) : v118;
  pipe_barrier(PIPE_ALL);
  // pto: %pto50
  __gm__ float* v130 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto50
  unsigned v131 = 40960;
  // pto: %pto50
  pto::Shape<1, 1, 1, 1, 8192> v132 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto50
  pto::Stride<131072, 131072, 131072, 131072, 1> v133 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto50
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v134 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v130 + v131, v132, v133);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v66, v134);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto51
  float v135 = v74.GetValue(v46);
  // pto: %pto52
  int32_t v136 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID5);
  // pto: %pto53
  bool v137 = v135 != v135 || v128 != v128;
  // pto: %pto53
  bool v138 = (v135 == v135 && v128 == v128) && v135 > v128;
  // pto: %pto56
  float v139 = v138 ? v135 : v128;
  // pto: %pto55, %pto57
  int32_t v140 = v138 ? (int32_t) ((uint32_t) v136 + (uint32_t) v39) : v129;
  pipe_barrier(PIPE_ALL);
  // pto: %pto58
  __gm__ float* v141 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto58
  unsigned v142 = 49152;
  // pto: %pto58
  pto::Shape<1, 1, 1, 1, 8192> v143 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto58
  pto::Stride<131072, 131072, 131072, 131072, 1> v144 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto58
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v145 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v141 + v142, v143, v144);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v66, v145);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto59
  float v146 = v74.GetValue(v46);
  // pto: %pto60
  int32_t v147 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID6);
  // pto: %pto61
  bool v148 = v146 != v146 || v139 != v139;
  // pto: %pto61
  bool v149 = (v146 == v146 && v139 == v139) && v146 > v139;
  // pto: %pto64
  float v150 = v149 ? v146 : v139;
  // pto: %pto63, %pto65
  int32_t v151 = v149 ? (int32_t) ((uint32_t) v147 + (uint32_t) v38) : v140;
  pipe_barrier(PIPE_ALL);
  // pto: %pto66
  __gm__ float* v152 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto66
  unsigned v153 = 57344;
  // pto: %pto66
  pto::Shape<1, 1, 1, 1, 8192> v154 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto66
  pto::Stride<131072, 131072, 131072, 131072, 1> v155 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto66
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v156 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v152 + v153, v154, v155);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v66, v156);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto67
  float v157 = v74.GetValue(v46);
  // pto: %pto68
  int32_t v158 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto69
  bool v159 = v157 != v157 || v150 != v150;
  // pto: %pto69
  bool v160 = (v157 == v157 && v150 == v150) && v157 > v150;
  // pto: %pto72
  float v161 = v160 ? v157 : v150;
  // pto: %pto71, %pto73
  int32_t v162 = v160 ? (int32_t) ((uint32_t) v158 + (uint32_t) v37) : v151;
  pipe_barrier(PIPE_ALL);
  // pto: %pto74
  __gm__ float* v163 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto74
  unsigned v164 = 65536;
  // pto: %pto74
  pto::Shape<1, 1, 1, 1, 8192> v165 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto74
  pto::Stride<131072, 131072, 131072, 131072, 1> v166 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto74
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v167 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v163 + v164, v165, v166);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TLOAD(v66, v167);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto75
  float v168 = v74.GetValue(v46);
  // pto: %pto76
  int32_t v169 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto77
  bool v170 = v168 != v168 || v161 != v161;
  // pto: %pto77
  bool v171 = (v168 == v168 && v161 == v161) && v168 > v161;
  // pto: %pto80
  float v172 = v171 ? v168 : v161;
  // pto: %pto79, %pto81
  int32_t v173 = v171 ? (int32_t) ((uint32_t) v169 + (uint32_t) v36) : v162;
  pipe_barrier(PIPE_ALL);
  // pto: %pto82
  __gm__ float* v174 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto82
  unsigned v175 = 73728;
  // pto: %pto82
  pto::Shape<1, 1, 1, 1, 8192> v176 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto82
  pto::Stride<131072, 131072, 131072, 131072, 1> v177 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto82
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v178 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v174 + v175, v176, v177);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v178);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto83
  float v179 = v74.GetValue(v46);
  // pto: %pto84
  int32_t v180 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto85
  bool v181 = v179 != v179 || v172 != v172;
  // pto: %pto85
  bool v182 = (v179 == v179 && v172 == v172) && v179 > v172;
  // pto: %pto88
  float v183 = v182 ? v179 : v172;
  // pto: %pto87, %pto89
  int32_t v184 = v182 ? (int32_t) ((uint32_t) v180 + (uint32_t) v35) : v173;
  pipe_barrier(PIPE_ALL);
  // pto: %pto90
  __gm__ float* v185 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto90
  unsigned v186 = 81920;
  // pto: %pto90
  pto::Shape<1, 1, 1, 1, 8192> v187 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto90
  pto::Stride<131072, 131072, 131072, 131072, 1> v188 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto90
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v189 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v185 + v186, v187, v188);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v189);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto91
  float v190 = v74.GetValue(v46);
  // pto: %pto92
  int32_t v191 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto93
  bool v192 = v190 != v190 || v183 != v183;
  // pto: %pto93
  bool v193 = (v190 == v190 && v183 == v183) && v190 > v183;
  // pto: %pto96
  float v194 = v193 ? v190 : v183;
  // pto: %pto95, %pto97
  int32_t v195 = v193 ? (int32_t) ((uint32_t) v191 + (uint32_t) v34) : v184;
  pipe_barrier(PIPE_ALL);
  // pto: %pto98
  __gm__ float* v196 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto98
  unsigned v197 = 90112;
  // pto: %pto98
  pto::Shape<1, 1, 1, 1, 8192> v198 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto98
  pto::Stride<131072, 131072, 131072, 131072, 1> v199 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto98
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v200 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v196 + v197, v198, v199);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v200);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto99
  float v201 = v74.GetValue(v46);
  // pto: %pto100
  int32_t v202 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto101
  bool v203 = v201 != v201 || v194 != v194;
  // pto: %pto101
  bool v204 = (v201 == v201 && v194 == v194) && v201 > v194;
  // pto: %pto104
  float v205 = v204 ? v201 : v194;
  // pto: %pto103, %pto105
  int32_t v206 = v204 ? (int32_t) ((uint32_t) v202 + (uint32_t) v33) : v195;
  pipe_barrier(PIPE_ALL);
  // pto: %pto106
  __gm__ float* v207 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto106
  unsigned v208 = 98304;
  // pto: %pto106
  pto::Shape<1, 1, 1, 1, 8192> v209 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto106
  pto::Stride<131072, 131072, 131072, 131072, 1> v210 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto106
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v211 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v207 + v208, v209, v210);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v211);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto107
  float v212 = v74.GetValue(v46);
  // pto: %pto108
  int32_t v213 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto109
  bool v214 = v212 != v212 || v205 != v205;
  // pto: %pto109
  bool v215 = (v212 == v212 && v205 == v205) && v212 > v205;
  // pto: %pto112
  float v216 = v215 ? v212 : v205;
  // pto: %pto111, %pto113
  int32_t v217 = v215 ? (int32_t) ((uint32_t) v213 + (uint32_t) v32) : v206;
  pipe_barrier(PIPE_ALL);
  // pto: %pto114
  __gm__ float* v218 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto114
  unsigned v219 = 106496;
  // pto: %pto114
  pto::Shape<1, 1, 1, 1, 8192> v220 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto114
  pto::Stride<131072, 131072, 131072, 131072, 1> v221 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto114
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v222 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v218 + v219, v220, v221);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v222);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto115
  float v223 = v74.GetValue(v46);
  // pto: %pto116
  int32_t v224 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto117
  bool v225 = v223 != v223 || v216 != v216;
  // pto: %pto117
  bool v226 = (v223 == v223 && v216 == v216) && v223 > v216;
  // pto: %pto120
  float v227 = v226 ? v223 : v216;
  // pto: %pto119, %pto121
  int32_t v228 = v226 ? (int32_t) ((uint32_t) v224 + (uint32_t) v31) : v217;
  pipe_barrier(PIPE_ALL);
  // pto: %pto122
  __gm__ float* v229 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto122
  unsigned v230 = 114688;
  // pto: %pto122
  pto::Shape<1, 1, 1, 1, 8192> v231 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto122
  pto::Stride<131072, 131072, 131072, 131072, 1> v232 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto122
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v233 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v229 + v230, v231, v232);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v233);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto123
  float v234 = v74.GetValue(v46);
  // pto: %pto124
  int32_t v235 = v72.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto125
  bool v236 = v234 != v234 || v227 != v227;
  // pto: %pto125
  bool v237 = (v234 == v234 && v227 == v227) && v234 > v227;
  // pto: %pto128
  float v238 = v237 ? v234 : v227;
  // pto: %pto127, %pto129
  int32_t v239 = v237 ? (int32_t) ((uint32_t) v235 + (uint32_t) v30) : v228;
  pipe_barrier(PIPE_ALL);
  // pto: %pto130
  __gm__ float* v240 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto130
  unsigned v241 = 122880;
  // pto: %pto130
  pto::Shape<1, 1, 1, 1, 8192> v242 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto130
  pto::Stride<131072, 131072, 131072, 131072, 1> v243 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto130
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v244 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v240 + v241, v242, v243);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v244);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v72, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v74, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto131
  float v245 = v74.GetValue(v46);
  // pto: %pto132
  int32_t v246 = v72.GetValue(v46);
  // pto: %pto133
  bool v247 = v245 != v245 || v238 != v238;
  // pto: %pto133, %pto135, %pto137
  int32_t v248 = (v245 == v245 && v238 == v238) && v245 > v238 ? (int32_t) ((uint32_t) v246 + (uint32_t) v29) : v239;
  pipe_barrier(PIPE_ALL);
  // pto: %pto138
  int64_t v249 = (int64_t) v248;
  v70.SetValue(v249, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  // pto: %pto140
  __gm__ int32_t* v250 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto140
  pto::Shape<1, 1, 1, 1, 1> v251 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto140
  pto::Stride<1, 1, 1, 1, 1> v252 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto140
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v253 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v250, v251, v252);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  TSTORE(v253, v70);
  // pto: %pto141
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v254;
  // pto: %pto141
  uint64_t v255 = (uint64_t) v23;
  TASSIGN(v254, v255);
  // pto: %pto142
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v256;
  // pto: %pto142
  uint64_t v257 = (uint64_t) v22;
  TASSIGN(v256, v257);
  // pto: %pto143
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v258;
  // pto: %pto143
  uint64_t v259 = (uint64_t) v21;
  TASSIGN(v258, v259);
  // pto: %pto147
  __gm__ float* v260 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto147
  unsigned v261 = 131072;
  // pto: %pto147
  pto::Shape<1, 1, 1, 1, 8192> v262 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto147
  pto::Stride<131072, 131072, 131072, 131072, 1> v263 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto147
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v264 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v260 + v261, v262, v263);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v264);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto148
  float v265 = v258.GetValue(v46);
  // pto: %pto149
  int32_t v266 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto150
  bool v267 = v265 != v265 || v45 != v45;
  // pto: %pto150
  bool v268 = (v265 == v265 && v45 == v45) && v265 > v45;
  // pto: %pto153
  float v269 = v268 ? v265 : v45;
  // pto: %pto154
  int32_t v270 = v268 ? v266 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto155
  __gm__ float* v271 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto155
  unsigned v272 = 139264;
  // pto: %pto155
  pto::Shape<1, 1, 1, 1, 8192> v273 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto155
  pto::Stride<131072, 131072, 131072, 131072, 1> v274 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto155
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v275 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v271 + v272, v273, v274);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v275);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto156
  float v276 = v258.GetValue(v46);
  // pto: %pto157
  int32_t v277 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto158
  bool v278 = v276 != v276 || v269 != v269;
  // pto: %pto158
  bool v279 = (v276 == v276 && v269 == v269) && v276 > v269;
  // pto: %pto161
  float v280 = v279 ? v276 : v269;
  // pto: %pto160, %pto162
  int32_t v281 = v279 ? (int32_t) ((uint32_t) v277 + (uint32_t) v43) : v270;
  pipe_barrier(PIPE_ALL);
  // pto: %pto163
  __gm__ float* v282 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto163
  unsigned v283 = 147456;
  // pto: %pto163
  pto::Shape<1, 1, 1, 1, 8192> v284 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto163
  pto::Stride<131072, 131072, 131072, 131072, 1> v285 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto163
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v286 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v282 + v283, v284, v285);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v286);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto164
  float v287 = v258.GetValue(v46);
  // pto: %pto165
  int32_t v288 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto166
  bool v289 = v287 != v287 || v280 != v280;
  // pto: %pto166
  bool v290 = (v287 == v287 && v280 == v280) && v287 > v280;
  // pto: %pto169
  float v291 = v290 ? v287 : v280;
  // pto: %pto168, %pto170
  int32_t v292 = v290 ? (int32_t) ((uint32_t) v288 + (uint32_t) v42) : v281;
  pipe_barrier(PIPE_ALL);
  // pto: %pto171
  __gm__ float* v293 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto171
  unsigned v294 = 155648;
  // pto: %pto171
  pto::Shape<1, 1, 1, 1, 8192> v295 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto171
  pto::Stride<131072, 131072, 131072, 131072, 1> v296 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto171
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v297 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v293 + v294, v295, v296);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v297);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto172
  float v298 = v258.GetValue(v46);
  // pto: %pto173
  int32_t v299 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto174
  bool v300 = v298 != v298 || v291 != v291;
  // pto: %pto174
  bool v301 = (v298 == v298 && v291 == v291) && v298 > v291;
  // pto: %pto177
  float v302 = v301 ? v298 : v291;
  // pto: %pto176, %pto178
  int32_t v303 = v301 ? (int32_t) ((uint32_t) v299 + (uint32_t) v41) : v292;
  pipe_barrier(PIPE_ALL);
  // pto: %pto179
  __gm__ float* v304 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto179
  unsigned v305 = 163840;
  // pto: %pto179
  pto::Shape<1, 1, 1, 1, 8192> v306 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto179
  pto::Stride<131072, 131072, 131072, 131072, 1> v307 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto179
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v308 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v304 + v305, v306, v307);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v308);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto180
  float v309 = v258.GetValue(v46);
  // pto: %pto181
  int32_t v310 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto182
  bool v311 = v309 != v309 || v302 != v302;
  // pto: %pto182
  bool v312 = (v309 == v309 && v302 == v302) && v309 > v302;
  // pto: %pto185
  float v313 = v312 ? v309 : v302;
  // pto: %pto184, %pto186
  int32_t v314 = v312 ? (int32_t) ((uint32_t) v310 + (uint32_t) v40) : v303;
  pipe_barrier(PIPE_ALL);
  // pto: %pto187
  __gm__ float* v315 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto187
  unsigned v316 = 172032;
  // pto: %pto187
  pto::Shape<1, 1, 1, 1, 8192> v317 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto187
  pto::Stride<131072, 131072, 131072, 131072, 1> v318 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto187
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v319 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v315 + v316, v317, v318);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v319);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto188
  float v320 = v258.GetValue(v46);
  // pto: %pto189
  int32_t v321 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto190
  bool v322 = v320 != v320 || v313 != v313;
  // pto: %pto190
  bool v323 = (v320 == v320 && v313 == v313) && v320 > v313;
  // pto: %pto193
  float v324 = v323 ? v320 : v313;
  // pto: %pto192, %pto194
  int32_t v325 = v323 ? (int32_t) ((uint32_t) v321 + (uint32_t) v39) : v314;
  pipe_barrier(PIPE_ALL);
  // pto: %pto195
  __gm__ float* v326 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto195
  unsigned v327 = 180224;
  // pto: %pto195
  pto::Shape<1, 1, 1, 1, 8192> v328 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto195
  pto::Stride<131072, 131072, 131072, 131072, 1> v329 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto195
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v330 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v326 + v327, v328, v329);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v330);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto196
  float v331 = v258.GetValue(v46);
  // pto: %pto197
  int32_t v332 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto198
  bool v333 = v331 != v331 || v324 != v324;
  // pto: %pto198
  bool v334 = (v331 == v331 && v324 == v324) && v331 > v324;
  // pto: %pto201
  float v335 = v334 ? v331 : v324;
  // pto: %pto200, %pto202
  int32_t v336 = v334 ? (int32_t) ((uint32_t) v332 + (uint32_t) v38) : v325;
  pipe_barrier(PIPE_ALL);
  // pto: %pto203
  __gm__ float* v337 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto203
  unsigned v338 = 188416;
  // pto: %pto203
  pto::Shape<1, 1, 1, 1, 8192> v339 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto203
  pto::Stride<131072, 131072, 131072, 131072, 1> v340 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto203
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v341 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v337 + v338, v339, v340);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v341);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto204
  float v342 = v258.GetValue(v46);
  // pto: %pto205
  int32_t v343 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto206
  bool v344 = v342 != v342 || v335 != v335;
  // pto: %pto206
  bool v345 = (v342 == v342 && v335 == v335) && v342 > v335;
  // pto: %pto209
  float v346 = v345 ? v342 : v335;
  // pto: %pto208, %pto210
  int32_t v347 = v345 ? (int32_t) ((uint32_t) v343 + (uint32_t) v37) : v336;
  pipe_barrier(PIPE_ALL);
  // pto: %pto211
  __gm__ float* v348 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto211
  unsigned v349 = 196608;
  // pto: %pto211
  pto::Shape<1, 1, 1, 1, 8192> v350 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto211
  pto::Stride<131072, 131072, 131072, 131072, 1> v351 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto211
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v352 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v348 + v349, v350, v351);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v352);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto212
  float v353 = v258.GetValue(v46);
  // pto: %pto213
  int32_t v354 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto214
  bool v355 = v353 != v353 || v346 != v346;
  // pto: %pto214
  bool v356 = (v353 == v353 && v346 == v346) && v353 > v346;
  // pto: %pto217
  float v357 = v356 ? v353 : v346;
  // pto: %pto216, %pto218
  int32_t v358 = v356 ? (int32_t) ((uint32_t) v354 + (uint32_t) v36) : v347;
  pipe_barrier(PIPE_ALL);
  // pto: %pto219
  __gm__ float* v359 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto219
  unsigned v360 = 204800;
  // pto: %pto219
  pto::Shape<1, 1, 1, 1, 8192> v361 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto219
  pto::Stride<131072, 131072, 131072, 131072, 1> v362 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto219
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v363 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v359 + v360, v361, v362);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v363);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto220
  float v364 = v258.GetValue(v46);
  // pto: %pto221
  int32_t v365 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto222
  bool v366 = v364 != v364 || v357 != v357;
  // pto: %pto222
  bool v367 = (v364 == v364 && v357 == v357) && v364 > v357;
  // pto: %pto225
  float v368 = v367 ? v364 : v357;
  // pto: %pto224, %pto226
  int32_t v369 = v367 ? (int32_t) ((uint32_t) v365 + (uint32_t) v35) : v358;
  pipe_barrier(PIPE_ALL);
  // pto: %pto227
  __gm__ float* v370 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto227
  unsigned v371 = 212992;
  // pto: %pto227
  pto::Shape<1, 1, 1, 1, 8192> v372 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto227
  pto::Stride<131072, 131072, 131072, 131072, 1> v373 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto227
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v374 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v370 + v371, v372, v373);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v374);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto228
  float v375 = v258.GetValue(v46);
  // pto: %pto229
  int32_t v376 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto230
  bool v377 = v375 != v375 || v368 != v368;
  // pto: %pto230
  bool v378 = (v375 == v375 && v368 == v368) && v375 > v368;
  // pto: %pto233
  float v379 = v378 ? v375 : v368;
  // pto: %pto232, %pto234
  int32_t v380 = v378 ? (int32_t) ((uint32_t) v376 + (uint32_t) v34) : v369;
  pipe_barrier(PIPE_ALL);
  // pto: %pto235
  __gm__ float* v381 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto235
  unsigned v382 = 221184;
  // pto: %pto235
  pto::Shape<1, 1, 1, 1, 8192> v383 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto235
  pto::Stride<131072, 131072, 131072, 131072, 1> v384 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto235
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v385 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v381 + v382, v383, v384);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v385);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto236
  float v386 = v258.GetValue(v46);
  // pto: %pto237
  int32_t v387 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto238
  bool v388 = v386 != v386 || v379 != v379;
  // pto: %pto238
  bool v389 = (v386 == v386 && v379 == v379) && v386 > v379;
  // pto: %pto241
  float v390 = v389 ? v386 : v379;
  // pto: %pto240, %pto242
  int32_t v391 = v389 ? (int32_t) ((uint32_t) v387 + (uint32_t) v33) : v380;
  pipe_barrier(PIPE_ALL);
  // pto: %pto243
  __gm__ float* v392 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto243
  unsigned v393 = 229376;
  // pto: %pto243
  pto::Shape<1, 1, 1, 1, 8192> v394 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto243
  pto::Stride<131072, 131072, 131072, 131072, 1> v395 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto243
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v396 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v392 + v393, v394, v395);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v396);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto244
  float v397 = v258.GetValue(v46);
  // pto: %pto245
  int32_t v398 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto246
  bool v399 = v397 != v397 || v390 != v390;
  // pto: %pto246
  bool v400 = (v397 == v397 && v390 == v390) && v397 > v390;
  // pto: %pto249
  float v401 = v400 ? v397 : v390;
  // pto: %pto248, %pto250
  int32_t v402 = v400 ? (int32_t) ((uint32_t) v398 + (uint32_t) v32) : v391;
  pipe_barrier(PIPE_ALL);
  // pto: %pto251
  __gm__ float* v403 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto251
  unsigned v404 = 237568;
  // pto: %pto251
  pto::Shape<1, 1, 1, 1, 8192> v405 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto251
  pto::Stride<131072, 131072, 131072, 131072, 1> v406 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto251
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v407 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v403 + v404, v405, v406);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v407);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto252
  float v408 = v258.GetValue(v46);
  // pto: %pto253
  int32_t v409 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto254
  bool v410 = v408 != v408 || v401 != v401;
  // pto: %pto254
  bool v411 = (v408 == v408 && v401 == v401) && v408 > v401;
  // pto: %pto257
  float v412 = v411 ? v408 : v401;
  // pto: %pto256, %pto258
  int32_t v413 = v411 ? (int32_t) ((uint32_t) v409 + (uint32_t) v31) : v402;
  pipe_barrier(PIPE_ALL);
  // pto: %pto259
  __gm__ float* v414 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto259
  unsigned v415 = 245760;
  // pto: %pto259
  pto::Shape<1, 1, 1, 1, 8192> v416 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto259
  pto::Stride<131072, 131072, 131072, 131072, 1> v417 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto259
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v418 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v414 + v415, v416, v417);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v418);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto260
  float v419 = v258.GetValue(v46);
  // pto: %pto261
  int32_t v420 = v256.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto262
  bool v421 = v419 != v419 || v412 != v412;
  // pto: %pto262
  bool v422 = (v419 == v419 && v412 == v412) && v419 > v412;
  // pto: %pto265
  float v423 = v422 ? v419 : v412;
  // pto: %pto264, %pto266
  int32_t v424 = v422 ? (int32_t) ((uint32_t) v420 + (uint32_t) v30) : v413;
  pipe_barrier(PIPE_ALL);
  // pto: %pto267
  __gm__ float* v425 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto267
  unsigned v426 = 253952;
  // pto: %pto267
  pto::Shape<1, 1, 1, 1, 8192> v427 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto267
  pto::Stride<131072, 131072, 131072, 131072, 1> v428 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto267
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v429 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v425 + v426, v427, v428);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v429);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v256, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v258, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto268
  float v430 = v258.GetValue(v46);
  // pto: %pto269
  int32_t v431 = v256.GetValue(v46);
  // pto: %pto270
  bool v432 = v430 != v430 || v423 != v423;
  // pto: %pto270, %pto272, %pto274
  int32_t v433 = (v430 == v430 && v423 == v423) && v430 > v423 ? (int32_t) ((uint32_t) v431 + (uint32_t) v29) : v424;
  pipe_barrier(PIPE_ALL);
  // pto: %pto275
  int64_t v434 = (int64_t) v433;
  v254.SetValue(v434, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
  // pto: %pto277
  __gm__ int32_t* v435 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto277
  unsigned v436 = 1;
  // pto: %pto277
  pto::Shape<1, 1, 1, 1, 1> v437 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto277
  pto::Stride<1, 1, 1, 1, 1> v438 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto277
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v439 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v435 + v436, v437, v438);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v439, v254);
  // pto: %pto278
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v440;
  // pto: %pto278
  uint64_t v441 = (uint64_t) v20;
  TASSIGN(v440, v441);
  // pto: %pto279
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v442;
  // pto: %pto279
  uint64_t v443 = (uint64_t) v19;
  TASSIGN(v442, v443);
  // pto: %pto280
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v444;
  // pto: %pto280
  uint64_t v445 = (uint64_t) v18;
  TASSIGN(v444, v445);
  // pto: %pto284
  __gm__ float* v446 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto284
  unsigned v447 = 262144;
  // pto: %pto284
  pto::Shape<1, 1, 1, 1, 8192> v448 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto284
  pto::Stride<131072, 131072, 131072, 131072, 1> v449 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto284
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v450 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v446 + v447, v448, v449);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v450);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto285
  float v451 = v444.GetValue(v46);
  // pto: %pto286
  int32_t v452 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto287
  bool v453 = v451 != v451 || v45 != v45;
  // pto: %pto287
  bool v454 = (v451 == v451 && v45 == v45) && v451 > v45;
  // pto: %pto290
  float v455 = v454 ? v451 : v45;
  // pto: %pto291
  int32_t v456 = v454 ? v452 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto292
  __gm__ float* v457 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto292
  unsigned v458 = 270336;
  // pto: %pto292
  pto::Shape<1, 1, 1, 1, 8192> v459 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto292
  pto::Stride<131072, 131072, 131072, 131072, 1> v460 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto292
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v461 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v457 + v458, v459, v460);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v461);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto293
  float v462 = v444.GetValue(v46);
  // pto: %pto294
  int32_t v463 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto295
  bool v464 = v462 != v462 || v455 != v455;
  // pto: %pto295
  bool v465 = (v462 == v462 && v455 == v455) && v462 > v455;
  // pto: %pto298
  float v466 = v465 ? v462 : v455;
  // pto: %pto297, %pto299
  int32_t v467 = v465 ? (int32_t) ((uint32_t) v463 + (uint32_t) v43) : v456;
  pipe_barrier(PIPE_ALL);
  // pto: %pto300
  __gm__ float* v468 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto300
  unsigned v469 = 278528;
  // pto: %pto300
  pto::Shape<1, 1, 1, 1, 8192> v470 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto300
  pto::Stride<131072, 131072, 131072, 131072, 1> v471 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto300
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v472 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v468 + v469, v470, v471);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v472);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto301
  float v473 = v444.GetValue(v46);
  // pto: %pto302
  int32_t v474 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto303
  bool v475 = v473 != v473 || v466 != v466;
  // pto: %pto303
  bool v476 = (v473 == v473 && v466 == v466) && v473 > v466;
  // pto: %pto306
  float v477 = v476 ? v473 : v466;
  // pto: %pto305, %pto307
  int32_t v478 = v476 ? (int32_t) ((uint32_t) v474 + (uint32_t) v42) : v467;
  pipe_barrier(PIPE_ALL);
  // pto: %pto308
  __gm__ float* v479 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto308
  unsigned v480 = 286720;
  // pto: %pto308
  pto::Shape<1, 1, 1, 1, 8192> v481 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto308
  pto::Stride<131072, 131072, 131072, 131072, 1> v482 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto308
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v483 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v479 + v480, v481, v482);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v483);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto309
  float v484 = v444.GetValue(v46);
  // pto: %pto310
  int32_t v485 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto311
  bool v486 = v484 != v484 || v477 != v477;
  // pto: %pto311
  bool v487 = (v484 == v484 && v477 == v477) && v484 > v477;
  // pto: %pto314
  float v488 = v487 ? v484 : v477;
  // pto: %pto313, %pto315
  int32_t v489 = v487 ? (int32_t) ((uint32_t) v485 + (uint32_t) v41) : v478;
  pipe_barrier(PIPE_ALL);
  // pto: %pto316
  __gm__ float* v490 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto316
  unsigned v491 = 294912;
  // pto: %pto316
  pto::Shape<1, 1, 1, 1, 8192> v492 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto316
  pto::Stride<131072, 131072, 131072, 131072, 1> v493 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto316
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v494 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v490 + v491, v492, v493);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v494);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto317
  float v495 = v444.GetValue(v46);
  // pto: %pto318
  int32_t v496 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto319
  bool v497 = v495 != v495 || v488 != v488;
  // pto: %pto319
  bool v498 = (v495 == v495 && v488 == v488) && v495 > v488;
  // pto: %pto322
  float v499 = v498 ? v495 : v488;
  // pto: %pto321, %pto323
  int32_t v500 = v498 ? (int32_t) ((uint32_t) v496 + (uint32_t) v40) : v489;
  pipe_barrier(PIPE_ALL);
  // pto: %pto324
  __gm__ float* v501 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto324
  unsigned v502 = 303104;
  // pto: %pto324
  pto::Shape<1, 1, 1, 1, 8192> v503 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto324
  pto::Stride<131072, 131072, 131072, 131072, 1> v504 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto324
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v505 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v501 + v502, v503, v504);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v505);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto325
  float v506 = v444.GetValue(v46);
  // pto: %pto326
  int32_t v507 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto327
  bool v508 = v506 != v506 || v499 != v499;
  // pto: %pto327
  bool v509 = (v506 == v506 && v499 == v499) && v506 > v499;
  // pto: %pto330
  float v510 = v509 ? v506 : v499;
  // pto: %pto329, %pto331
  int32_t v511 = v509 ? (int32_t) ((uint32_t) v507 + (uint32_t) v39) : v500;
  pipe_barrier(PIPE_ALL);
  // pto: %pto332
  __gm__ float* v512 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto332
  unsigned v513 = 311296;
  // pto: %pto332
  pto::Shape<1, 1, 1, 1, 8192> v514 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto332
  pto::Stride<131072, 131072, 131072, 131072, 1> v515 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto332
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v516 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v512 + v513, v514, v515);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v516);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto333
  float v517 = v444.GetValue(v46);
  // pto: %pto334
  int32_t v518 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto335
  bool v519 = v517 != v517 || v510 != v510;
  // pto: %pto335
  bool v520 = (v517 == v517 && v510 == v510) && v517 > v510;
  // pto: %pto338
  float v521 = v520 ? v517 : v510;
  // pto: %pto337, %pto339
  int32_t v522 = v520 ? (int32_t) ((uint32_t) v518 + (uint32_t) v38) : v511;
  pipe_barrier(PIPE_ALL);
  // pto: %pto340
  __gm__ float* v523 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto340
  unsigned v524 = 319488;
  // pto: %pto340
  pto::Shape<1, 1, 1, 1, 8192> v525 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto340
  pto::Stride<131072, 131072, 131072, 131072, 1> v526 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto340
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v527 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v523 + v524, v525, v526);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v527);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto341
  float v528 = v444.GetValue(v46);
  // pto: %pto342
  int32_t v529 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto343
  bool v530 = v528 != v528 || v521 != v521;
  // pto: %pto343
  bool v531 = (v528 == v528 && v521 == v521) && v528 > v521;
  // pto: %pto346
  float v532 = v531 ? v528 : v521;
  // pto: %pto345, %pto347
  int32_t v533 = v531 ? (int32_t) ((uint32_t) v529 + (uint32_t) v37) : v522;
  pipe_barrier(PIPE_ALL);
  // pto: %pto348
  __gm__ float* v534 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto348
  unsigned v535 = 327680;
  // pto: %pto348
  pto::Shape<1, 1, 1, 1, 8192> v536 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto348
  pto::Stride<131072, 131072, 131072, 131072, 1> v537 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto348
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v538 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v534 + v535, v536, v537);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v538);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto349
  float v539 = v444.GetValue(v46);
  // pto: %pto350
  int32_t v540 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto351
  bool v541 = v539 != v539 || v532 != v532;
  // pto: %pto351
  bool v542 = (v539 == v539 && v532 == v532) && v539 > v532;
  // pto: %pto354
  float v543 = v542 ? v539 : v532;
  // pto: %pto353, %pto355
  int32_t v544 = v542 ? (int32_t) ((uint32_t) v540 + (uint32_t) v36) : v533;
  pipe_barrier(PIPE_ALL);
  // pto: %pto356
  __gm__ float* v545 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto356
  unsigned v546 = 335872;
  // pto: %pto356
  pto::Shape<1, 1, 1, 1, 8192> v547 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto356
  pto::Stride<131072, 131072, 131072, 131072, 1> v548 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto356
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v549 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v545 + v546, v547, v548);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v549);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto357
  float v550 = v444.GetValue(v46);
  // pto: %pto358
  int32_t v551 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto359
  bool v552 = v550 != v550 || v543 != v543;
  // pto: %pto359
  bool v553 = (v550 == v550 && v543 == v543) && v550 > v543;
  // pto: %pto362
  float v554 = v553 ? v550 : v543;
  // pto: %pto361, %pto363
  int32_t v555 = v553 ? (int32_t) ((uint32_t) v551 + (uint32_t) v35) : v544;
  pipe_barrier(PIPE_ALL);
  // pto: %pto364
  __gm__ float* v556 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto364
  unsigned v557 = 344064;
  // pto: %pto364
  pto::Shape<1, 1, 1, 1, 8192> v558 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto364
  pto::Stride<131072, 131072, 131072, 131072, 1> v559 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto364
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v560 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v556 + v557, v558, v559);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v560);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto365
  float v561 = v444.GetValue(v46);
  // pto: %pto366
  int32_t v562 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto367
  bool v563 = v561 != v561 || v554 != v554;
  // pto: %pto367
  bool v564 = (v561 == v561 && v554 == v554) && v561 > v554;
  // pto: %pto370
  float v565 = v564 ? v561 : v554;
  // pto: %pto369, %pto371
  int32_t v566 = v564 ? (int32_t) ((uint32_t) v562 + (uint32_t) v34) : v555;
  pipe_barrier(PIPE_ALL);
  // pto: %pto372
  __gm__ float* v567 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto372
  unsigned v568 = 352256;
  // pto: %pto372
  pto::Shape<1, 1, 1, 1, 8192> v569 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto372
  pto::Stride<131072, 131072, 131072, 131072, 1> v570 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto372
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v571 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v567 + v568, v569, v570);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v571);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto373
  float v572 = v444.GetValue(v46);
  // pto: %pto374
  int32_t v573 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto375
  bool v574 = v572 != v572 || v565 != v565;
  // pto: %pto375
  bool v575 = (v572 == v572 && v565 == v565) && v572 > v565;
  // pto: %pto378
  float v576 = v575 ? v572 : v565;
  // pto: %pto377, %pto379
  int32_t v577 = v575 ? (int32_t) ((uint32_t) v573 + (uint32_t) v33) : v566;
  pipe_barrier(PIPE_ALL);
  // pto: %pto380
  __gm__ float* v578 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto380
  unsigned v579 = 360448;
  // pto: %pto380
  pto::Shape<1, 1, 1, 1, 8192> v580 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto380
  pto::Stride<131072, 131072, 131072, 131072, 1> v581 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto380
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v582 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v578 + v579, v580, v581);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v582);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto381
  float v583 = v444.GetValue(v46);
  // pto: %pto382
  int32_t v584 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto383
  bool v585 = v583 != v583 || v576 != v576;
  // pto: %pto383
  bool v586 = (v583 == v583 && v576 == v576) && v583 > v576;
  // pto: %pto386
  float v587 = v586 ? v583 : v576;
  // pto: %pto385, %pto387
  int32_t v588 = v586 ? (int32_t) ((uint32_t) v584 + (uint32_t) v32) : v577;
  pipe_barrier(PIPE_ALL);
  // pto: %pto388
  __gm__ float* v589 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto388
  unsigned v590 = 368640;
  // pto: %pto388
  pto::Shape<1, 1, 1, 1, 8192> v591 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto388
  pto::Stride<131072, 131072, 131072, 131072, 1> v592 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto388
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v593 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v589 + v590, v591, v592);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v593);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto389
  float v594 = v444.GetValue(v46);
  // pto: %pto390
  int32_t v595 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto391
  bool v596 = v594 != v594 || v587 != v587;
  // pto: %pto391
  bool v597 = (v594 == v594 && v587 == v587) && v594 > v587;
  // pto: %pto394
  float v598 = v597 ? v594 : v587;
  // pto: %pto393, %pto395
  int32_t v599 = v597 ? (int32_t) ((uint32_t) v595 + (uint32_t) v31) : v588;
  pipe_barrier(PIPE_ALL);
  // pto: %pto396
  __gm__ float* v600 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto396
  unsigned v601 = 376832;
  // pto: %pto396
  pto::Shape<1, 1, 1, 1, 8192> v602 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto396
  pto::Stride<131072, 131072, 131072, 131072, 1> v603 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto396
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v604 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v600 + v601, v602, v603);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v604);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto397
  float v605 = v444.GetValue(v46);
  // pto: %pto398
  int32_t v606 = v442.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto399
  bool v607 = v605 != v605 || v598 != v598;
  // pto: %pto399
  bool v608 = (v605 == v605 && v598 == v598) && v605 > v598;
  // pto: %pto402
  float v609 = v608 ? v605 : v598;
  // pto: %pto401, %pto403
  int32_t v610 = v608 ? (int32_t) ((uint32_t) v606 + (uint32_t) v30) : v599;
  pipe_barrier(PIPE_ALL);
  // pto: %pto404
  __gm__ float* v611 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto404
  unsigned v612 = 385024;
  // pto: %pto404
  pto::Shape<1, 1, 1, 1, 8192> v613 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto404
  pto::Stride<131072, 131072, 131072, 131072, 1> v614 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto404
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v615 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v611 + v612, v613, v614);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v615);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v442, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v444, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto405
  float v616 = v444.GetValue(v46);
  // pto: %pto406
  int32_t v617 = v442.GetValue(v46);
  // pto: %pto407
  bool v618 = v616 != v616 || v609 != v609;
  // pto: %pto407, %pto409, %pto411
  int32_t v619 = (v616 == v616 && v609 == v609) && v616 > v609 ? (int32_t) ((uint32_t) v617 + (uint32_t) v29) : v610;
  pipe_barrier(PIPE_ALL);
  // pto: %pto412
  int64_t v620 = (int64_t) v619;
  v440.SetValue(v620, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
  // pto: %pto414
  __gm__ int32_t* v621 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto414
  unsigned v622 = 2;
  // pto: %pto414
  pto::Shape<1, 1, 1, 1, 1> v623 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto414
  pto::Stride<1, 1, 1, 1, 1> v624 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto414
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v625 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v621 + v622, v623, v624);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v625, v440);
  // pto: %pto415
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v626;
  // pto: %pto415
  uint64_t v627 = (uint64_t) v17;
  TASSIGN(v626, v627);
  // pto: %pto416
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v628;
  // pto: %pto416
  uint64_t v629 = (uint64_t) v16;
  TASSIGN(v628, v629);
  // pto: %pto417
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v630;
  // pto: %pto417
  uint64_t v631 = (uint64_t) v15;
  TASSIGN(v630, v631);
  // pto: %pto421
  __gm__ float* v632 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto421
  unsigned v633 = 393216;
  // pto: %pto421
  pto::Shape<1, 1, 1, 1, 8192> v634 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto421
  pto::Stride<131072, 131072, 131072, 131072, 1> v635 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto421
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v636 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v632 + v633, v634, v635);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v636);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto422
  float v637 = v630.GetValue(v46);
  // pto: %pto423
  int32_t v638 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto424
  bool v639 = v637 != v637 || v45 != v45;
  // pto: %pto424
  bool v640 = (v637 == v637 && v45 == v45) && v637 > v45;
  // pto: %pto427
  float v641 = v640 ? v637 : v45;
  // pto: %pto428
  int32_t v642 = v640 ? v638 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto429
  __gm__ float* v643 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto429
  unsigned v644 = 401408;
  // pto: %pto429
  pto::Shape<1, 1, 1, 1, 8192> v645 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto429
  pto::Stride<131072, 131072, 131072, 131072, 1> v646 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto429
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v647 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v643 + v644, v645, v646);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v647);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto430
  float v648 = v630.GetValue(v46);
  // pto: %pto431
  int32_t v649 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto432
  bool v650 = v648 != v648 || v641 != v641;
  // pto: %pto432
  bool v651 = (v648 == v648 && v641 == v641) && v648 > v641;
  // pto: %pto435
  float v652 = v651 ? v648 : v641;
  // pto: %pto434, %pto436
  int32_t v653 = v651 ? (int32_t) ((uint32_t) v649 + (uint32_t) v43) : v642;
  pipe_barrier(PIPE_ALL);
  // pto: %pto437
  __gm__ float* v654 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto437
  unsigned v655 = 409600;
  // pto: %pto437
  pto::Shape<1, 1, 1, 1, 8192> v656 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto437
  pto::Stride<131072, 131072, 131072, 131072, 1> v657 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto437
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v658 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v654 + v655, v656, v657);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v658);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto438
  float v659 = v630.GetValue(v46);
  // pto: %pto439
  int32_t v660 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto440
  bool v661 = v659 != v659 || v652 != v652;
  // pto: %pto440
  bool v662 = (v659 == v659 && v652 == v652) && v659 > v652;
  // pto: %pto443
  float v663 = v662 ? v659 : v652;
  // pto: %pto442, %pto444
  int32_t v664 = v662 ? (int32_t) ((uint32_t) v660 + (uint32_t) v42) : v653;
  pipe_barrier(PIPE_ALL);
  // pto: %pto445
  __gm__ float* v665 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto445
  unsigned v666 = 417792;
  // pto: %pto445
  pto::Shape<1, 1, 1, 1, 8192> v667 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto445
  pto::Stride<131072, 131072, 131072, 131072, 1> v668 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto445
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v669 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v665 + v666, v667, v668);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v669);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto446
  float v670 = v630.GetValue(v46);
  // pto: %pto447
  int32_t v671 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto448
  bool v672 = v670 != v670 || v663 != v663;
  // pto: %pto448
  bool v673 = (v670 == v670 && v663 == v663) && v670 > v663;
  // pto: %pto451
  float v674 = v673 ? v670 : v663;
  // pto: %pto450, %pto452
  int32_t v675 = v673 ? (int32_t) ((uint32_t) v671 + (uint32_t) v41) : v664;
  pipe_barrier(PIPE_ALL);
  // pto: %pto453
  __gm__ float* v676 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto453
  unsigned v677 = 425984;
  // pto: %pto453
  pto::Shape<1, 1, 1, 1, 8192> v678 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto453
  pto::Stride<131072, 131072, 131072, 131072, 1> v679 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto453
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v680 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v676 + v677, v678, v679);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v680);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto454
  float v681 = v630.GetValue(v46);
  // pto: %pto455
  int32_t v682 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto456
  bool v683 = v681 != v681 || v674 != v674;
  // pto: %pto456
  bool v684 = (v681 == v681 && v674 == v674) && v681 > v674;
  // pto: %pto459
  float v685 = v684 ? v681 : v674;
  // pto: %pto458, %pto460
  int32_t v686 = v684 ? (int32_t) ((uint32_t) v682 + (uint32_t) v40) : v675;
  pipe_barrier(PIPE_ALL);
  // pto: %pto461
  __gm__ float* v687 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto461
  unsigned v688 = 434176;
  // pto: %pto461
  pto::Shape<1, 1, 1, 1, 8192> v689 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto461
  pto::Stride<131072, 131072, 131072, 131072, 1> v690 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto461
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v691 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v687 + v688, v689, v690);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v691);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto462
  float v692 = v630.GetValue(v46);
  // pto: %pto463
  int32_t v693 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto464
  bool v694 = v692 != v692 || v685 != v685;
  // pto: %pto464
  bool v695 = (v692 == v692 && v685 == v685) && v692 > v685;
  // pto: %pto467
  float v696 = v695 ? v692 : v685;
  // pto: %pto466, %pto468
  int32_t v697 = v695 ? (int32_t) ((uint32_t) v693 + (uint32_t) v39) : v686;
  pipe_barrier(PIPE_ALL);
  // pto: %pto469
  __gm__ float* v698 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto469
  unsigned v699 = 442368;
  // pto: %pto469
  pto::Shape<1, 1, 1, 1, 8192> v700 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto469
  pto::Stride<131072, 131072, 131072, 131072, 1> v701 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto469
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v702 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v698 + v699, v700, v701);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v702);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto470
  float v703 = v630.GetValue(v46);
  // pto: %pto471
  int32_t v704 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto472
  bool v705 = v703 != v703 || v696 != v696;
  // pto: %pto472
  bool v706 = (v703 == v703 && v696 == v696) && v703 > v696;
  // pto: %pto475
  float v707 = v706 ? v703 : v696;
  // pto: %pto474, %pto476
  int32_t v708 = v706 ? (int32_t) ((uint32_t) v704 + (uint32_t) v38) : v697;
  pipe_barrier(PIPE_ALL);
  // pto: %pto477
  __gm__ float* v709 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto477
  unsigned v710 = 450560;
  // pto: %pto477
  pto::Shape<1, 1, 1, 1, 8192> v711 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto477
  pto::Stride<131072, 131072, 131072, 131072, 1> v712 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto477
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v713 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v709 + v710, v711, v712);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v713);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto478
  float v714 = v630.GetValue(v46);
  // pto: %pto479
  int32_t v715 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto480
  bool v716 = v714 != v714 || v707 != v707;
  // pto: %pto480
  bool v717 = (v714 == v714 && v707 == v707) && v714 > v707;
  // pto: %pto483
  float v718 = v717 ? v714 : v707;
  // pto: %pto482, %pto484
  int32_t v719 = v717 ? (int32_t) ((uint32_t) v715 + (uint32_t) v37) : v708;
  pipe_barrier(PIPE_ALL);
  // pto: %pto485
  __gm__ float* v720 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto485
  unsigned v721 = 458752;
  // pto: %pto485
  pto::Shape<1, 1, 1, 1, 8192> v722 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto485
  pto::Stride<131072, 131072, 131072, 131072, 1> v723 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto485
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v724 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v720 + v721, v722, v723);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v724);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto486
  float v725 = v630.GetValue(v46);
  // pto: %pto487
  int32_t v726 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto488
  bool v727 = v725 != v725 || v718 != v718;
  // pto: %pto488
  bool v728 = (v725 == v725 && v718 == v718) && v725 > v718;
  // pto: %pto491
  float v729 = v728 ? v725 : v718;
  // pto: %pto490, %pto492
  int32_t v730 = v728 ? (int32_t) ((uint32_t) v726 + (uint32_t) v36) : v719;
  pipe_barrier(PIPE_ALL);
  // pto: %pto493
  __gm__ float* v731 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto493
  unsigned v732 = 466944;
  // pto: %pto493
  pto::Shape<1, 1, 1, 1, 8192> v733 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto493
  pto::Stride<131072, 131072, 131072, 131072, 1> v734 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto493
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v735 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v731 + v732, v733, v734);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v735);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto494
  float v736 = v630.GetValue(v46);
  // pto: %pto495
  int32_t v737 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto496
  bool v738 = v736 != v736 || v729 != v729;
  // pto: %pto496
  bool v739 = (v736 == v736 && v729 == v729) && v736 > v729;
  // pto: %pto499
  float v740 = v739 ? v736 : v729;
  // pto: %pto498, %pto500
  int32_t v741 = v739 ? (int32_t) ((uint32_t) v737 + (uint32_t) v35) : v730;
  pipe_barrier(PIPE_ALL);
  // pto: %pto501
  __gm__ float* v742 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto501
  unsigned v743 = 475136;
  // pto: %pto501
  pto::Shape<1, 1, 1, 1, 8192> v744 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto501
  pto::Stride<131072, 131072, 131072, 131072, 1> v745 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto501
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v746 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v742 + v743, v744, v745);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v746);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto502
  float v747 = v630.GetValue(v46);
  // pto: %pto503
  int32_t v748 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto504
  bool v749 = v747 != v747 || v740 != v740;
  // pto: %pto504
  bool v750 = (v747 == v747 && v740 == v740) && v747 > v740;
  // pto: %pto507
  float v751 = v750 ? v747 : v740;
  // pto: %pto506, %pto508
  int32_t v752 = v750 ? (int32_t) ((uint32_t) v748 + (uint32_t) v34) : v741;
  pipe_barrier(PIPE_ALL);
  // pto: %pto509
  __gm__ float* v753 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto509
  unsigned v754 = 483328;
  // pto: %pto509
  pto::Shape<1, 1, 1, 1, 8192> v755 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto509
  pto::Stride<131072, 131072, 131072, 131072, 1> v756 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto509
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v757 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v753 + v754, v755, v756);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v757);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto510
  float v758 = v630.GetValue(v46);
  // pto: %pto511
  int32_t v759 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto512
  bool v760 = v758 != v758 || v751 != v751;
  // pto: %pto512
  bool v761 = (v758 == v758 && v751 == v751) && v758 > v751;
  // pto: %pto515
  float v762 = v761 ? v758 : v751;
  // pto: %pto514, %pto516
  int32_t v763 = v761 ? (int32_t) ((uint32_t) v759 + (uint32_t) v33) : v752;
  pipe_barrier(PIPE_ALL);
  // pto: %pto517
  __gm__ float* v764 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto517
  unsigned v765 = 491520;
  // pto: %pto517
  pto::Shape<1, 1, 1, 1, 8192> v766 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto517
  pto::Stride<131072, 131072, 131072, 131072, 1> v767 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto517
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v768 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v764 + v765, v766, v767);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v768);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto518
  float v769 = v630.GetValue(v46);
  // pto: %pto519
  int32_t v770 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto520
  bool v771 = v769 != v769 || v762 != v762;
  // pto: %pto520
  bool v772 = (v769 == v769 && v762 == v762) && v769 > v762;
  // pto: %pto523
  float v773 = v772 ? v769 : v762;
  // pto: %pto522, %pto524
  int32_t v774 = v772 ? (int32_t) ((uint32_t) v770 + (uint32_t) v32) : v763;
  pipe_barrier(PIPE_ALL);
  // pto: %pto525
  __gm__ float* v775 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto525
  unsigned v776 = 499712;
  // pto: %pto525
  pto::Shape<1, 1, 1, 1, 8192> v777 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto525
  pto::Stride<131072, 131072, 131072, 131072, 1> v778 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto525
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v779 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v775 + v776, v777, v778);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v779);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto526
  float v780 = v630.GetValue(v46);
  // pto: %pto527
  int32_t v781 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto528
  bool v782 = v780 != v780 || v773 != v773;
  // pto: %pto528
  bool v783 = (v780 == v780 && v773 == v773) && v780 > v773;
  // pto: %pto531
  float v784 = v783 ? v780 : v773;
  // pto: %pto530, %pto532
  int32_t v785 = v783 ? (int32_t) ((uint32_t) v781 + (uint32_t) v31) : v774;
  pipe_barrier(PIPE_ALL);
  // pto: %pto533
  __gm__ float* v786 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto533
  unsigned v787 = 507904;
  // pto: %pto533
  pto::Shape<1, 1, 1, 1, 8192> v788 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto533
  pto::Stride<131072, 131072, 131072, 131072, 1> v789 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto533
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v790 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v786 + v787, v788, v789);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v790);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto534
  float v791 = v630.GetValue(v46);
  // pto: %pto535
  int32_t v792 = v628.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto536
  bool v793 = v791 != v791 || v784 != v784;
  // pto: %pto536
  bool v794 = (v791 == v791 && v784 == v784) && v791 > v784;
  // pto: %pto539
  float v795 = v794 ? v791 : v784;
  // pto: %pto538, %pto540
  int32_t v796 = v794 ? (int32_t) ((uint32_t) v792 + (uint32_t) v30) : v785;
  pipe_barrier(PIPE_ALL);
  // pto: %pto541
  __gm__ float* v797 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto541
  unsigned v798 = 516096;
  // pto: %pto541
  pto::Shape<1, 1, 1, 1, 8192> v799 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto541
  pto::Stride<131072, 131072, 131072, 131072, 1> v800 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto541
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v801 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v797 + v798, v799, v800);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v801);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v628, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v630, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto542
  float v802 = v630.GetValue(v46);
  // pto: %pto543
  int32_t v803 = v628.GetValue(v46);
  // pto: %pto544
  bool v804 = v802 != v802 || v795 != v795;
  // pto: %pto544, %pto546, %pto548
  int32_t v805 = (v802 == v802 && v795 == v795) && v802 > v795 ? (int32_t) ((uint32_t) v803 + (uint32_t) v29) : v796;
  pipe_barrier(PIPE_ALL);
  // pto: %pto549
  int64_t v806 = (int64_t) v805;
  v626.SetValue(v806, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
  // pto: %pto551
  __gm__ int32_t* v807 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto551
  unsigned v808 = 3;
  // pto: %pto551
  pto::Shape<1, 1, 1, 1, 1> v809 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto551
  pto::Stride<1, 1, 1, 1, 1> v810 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto551
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v811 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v807 + v808, v809, v810);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v811, v626);
  // pto: %pto552
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v812;
  // pto: %pto552
  uint64_t v813 = (uint64_t) v14;
  TASSIGN(v812, v813);
  // pto: %pto553
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v814;
  // pto: %pto553
  uint64_t v815 = (uint64_t) v13;
  TASSIGN(v814, v815);
  // pto: %pto554
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v816;
  // pto: %pto554
  uint64_t v817 = (uint64_t) v12;
  TASSIGN(v816, v817);
  // pto: %pto558
  __gm__ float* v818 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto558
  unsigned v819 = 524288;
  // pto: %pto558
  pto::Shape<1, 1, 1, 1, 8192> v820 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto558
  pto::Stride<131072, 131072, 131072, 131072, 1> v821 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto558
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v822 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v818 + v819, v820, v821);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v822);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto559
  float v823 = v816.GetValue(v46);
  // pto: %pto560
  int32_t v824 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto561
  bool v825 = v823 != v823 || v45 != v45;
  // pto: %pto561
  bool v826 = (v823 == v823 && v45 == v45) && v823 > v45;
  // pto: %pto564
  float v827 = v826 ? v823 : v45;
  // pto: %pto565
  int32_t v828 = v826 ? v824 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto566
  __gm__ float* v829 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto566
  unsigned v830 = 532480;
  // pto: %pto566
  pto::Shape<1, 1, 1, 1, 8192> v831 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto566
  pto::Stride<131072, 131072, 131072, 131072, 1> v832 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto566
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v833 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v829 + v830, v831, v832);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v833);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto567
  float v834 = v816.GetValue(v46);
  // pto: %pto568
  int32_t v835 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto569
  bool v836 = v834 != v834 || v827 != v827;
  // pto: %pto569
  bool v837 = (v834 == v834 && v827 == v827) && v834 > v827;
  // pto: %pto572
  float v838 = v837 ? v834 : v827;
  // pto: %pto571, %pto573
  int32_t v839 = v837 ? (int32_t) ((uint32_t) v835 + (uint32_t) v43) : v828;
  pipe_barrier(PIPE_ALL);
  // pto: %pto574
  __gm__ float* v840 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto574
  unsigned v841 = 540672;
  // pto: %pto574
  pto::Shape<1, 1, 1, 1, 8192> v842 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto574
  pto::Stride<131072, 131072, 131072, 131072, 1> v843 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto574
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v844 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v840 + v841, v842, v843);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v844);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto575
  float v845 = v816.GetValue(v46);
  // pto: %pto576
  int32_t v846 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto577
  bool v847 = v845 != v845 || v838 != v838;
  // pto: %pto577
  bool v848 = (v845 == v845 && v838 == v838) && v845 > v838;
  // pto: %pto580
  float v849 = v848 ? v845 : v838;
  // pto: %pto579, %pto581
  int32_t v850 = v848 ? (int32_t) ((uint32_t) v846 + (uint32_t) v42) : v839;
  pipe_barrier(PIPE_ALL);
  // pto: %pto582
  __gm__ float* v851 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto582
  unsigned v852 = 548864;
  // pto: %pto582
  pto::Shape<1, 1, 1, 1, 8192> v853 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto582
  pto::Stride<131072, 131072, 131072, 131072, 1> v854 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto582
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v855 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v851 + v852, v853, v854);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v855);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto583
  float v856 = v816.GetValue(v46);
  // pto: %pto584
  int32_t v857 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto585
  bool v858 = v856 != v856 || v849 != v849;
  // pto: %pto585
  bool v859 = (v856 == v856 && v849 == v849) && v856 > v849;
  // pto: %pto588
  float v860 = v859 ? v856 : v849;
  // pto: %pto587, %pto589
  int32_t v861 = v859 ? (int32_t) ((uint32_t) v857 + (uint32_t) v41) : v850;
  pipe_barrier(PIPE_ALL);
  // pto: %pto590
  __gm__ float* v862 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto590
  unsigned v863 = 557056;
  // pto: %pto590
  pto::Shape<1, 1, 1, 1, 8192> v864 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto590
  pto::Stride<131072, 131072, 131072, 131072, 1> v865 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto590
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v866 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v862 + v863, v864, v865);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v866);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto591
  float v867 = v816.GetValue(v46);
  // pto: %pto592
  int32_t v868 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto593
  bool v869 = v867 != v867 || v860 != v860;
  // pto: %pto593
  bool v870 = (v867 == v867 && v860 == v860) && v867 > v860;
  // pto: %pto596
  float v871 = v870 ? v867 : v860;
  // pto: %pto595, %pto597
  int32_t v872 = v870 ? (int32_t) ((uint32_t) v868 + (uint32_t) v40) : v861;
  pipe_barrier(PIPE_ALL);
  // pto: %pto598
  __gm__ float* v873 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto598
  unsigned v874 = 565248;
  // pto: %pto598
  pto::Shape<1, 1, 1, 1, 8192> v875 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto598
  pto::Stride<131072, 131072, 131072, 131072, 1> v876 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto598
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v877 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v873 + v874, v875, v876);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v877);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto599
  float v878 = v816.GetValue(v46);
  // pto: %pto600
  int32_t v879 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto601
  bool v880 = v878 != v878 || v871 != v871;
  // pto: %pto601
  bool v881 = (v878 == v878 && v871 == v871) && v878 > v871;
  // pto: %pto604
  float v882 = v881 ? v878 : v871;
  // pto: %pto603, %pto605
  int32_t v883 = v881 ? (int32_t) ((uint32_t) v879 + (uint32_t) v39) : v872;
  pipe_barrier(PIPE_ALL);
  // pto: %pto606
  __gm__ float* v884 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto606
  unsigned v885 = 573440;
  // pto: %pto606
  pto::Shape<1, 1, 1, 1, 8192> v886 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto606
  pto::Stride<131072, 131072, 131072, 131072, 1> v887 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto606
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v888 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v884 + v885, v886, v887);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v888);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto607
  float v889 = v816.GetValue(v46);
  // pto: %pto608
  int32_t v890 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto609
  bool v891 = v889 != v889 || v882 != v882;
  // pto: %pto609
  bool v892 = (v889 == v889 && v882 == v882) && v889 > v882;
  // pto: %pto612
  float v893 = v892 ? v889 : v882;
  // pto: %pto611, %pto613
  int32_t v894 = v892 ? (int32_t) ((uint32_t) v890 + (uint32_t) v38) : v883;
  pipe_barrier(PIPE_ALL);
  // pto: %pto614
  __gm__ float* v895 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto614
  unsigned v896 = 581632;
  // pto: %pto614
  pto::Shape<1, 1, 1, 1, 8192> v897 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto614
  pto::Stride<131072, 131072, 131072, 131072, 1> v898 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto614
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v899 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v895 + v896, v897, v898);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v899);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto615
  float v900 = v816.GetValue(v46);
  // pto: %pto616
  int32_t v901 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto617
  bool v902 = v900 != v900 || v893 != v893;
  // pto: %pto617
  bool v903 = (v900 == v900 && v893 == v893) && v900 > v893;
  // pto: %pto620
  float v904 = v903 ? v900 : v893;
  // pto: %pto619, %pto621
  int32_t v905 = v903 ? (int32_t) ((uint32_t) v901 + (uint32_t) v37) : v894;
  pipe_barrier(PIPE_ALL);
  // pto: %pto622
  __gm__ float* v906 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto622
  unsigned v907 = 589824;
  // pto: %pto622
  pto::Shape<1, 1, 1, 1, 8192> v908 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto622
  pto::Stride<131072, 131072, 131072, 131072, 1> v909 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto622
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v910 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v906 + v907, v908, v909);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v910);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto623
  float v911 = v816.GetValue(v46);
  // pto: %pto624
  int32_t v912 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto625
  bool v913 = v911 != v911 || v904 != v904;
  // pto: %pto625
  bool v914 = (v911 == v911 && v904 == v904) && v911 > v904;
  // pto: %pto628
  float v915 = v914 ? v911 : v904;
  // pto: %pto627, %pto629
  int32_t v916 = v914 ? (int32_t) ((uint32_t) v912 + (uint32_t) v36) : v905;
  pipe_barrier(PIPE_ALL);
  // pto: %pto630
  __gm__ float* v917 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto630
  unsigned v918 = 598016;
  // pto: %pto630
  pto::Shape<1, 1, 1, 1, 8192> v919 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto630
  pto::Stride<131072, 131072, 131072, 131072, 1> v920 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto630
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v921 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v917 + v918, v919, v920);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v921);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto631
  float v922 = v816.GetValue(v46);
  // pto: %pto632
  int32_t v923 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto633
  bool v924 = v922 != v922 || v915 != v915;
  // pto: %pto633
  bool v925 = (v922 == v922 && v915 == v915) && v922 > v915;
  // pto: %pto636
  float v926 = v925 ? v922 : v915;
  // pto: %pto635, %pto637
  int32_t v927 = v925 ? (int32_t) ((uint32_t) v923 + (uint32_t) v35) : v916;
  pipe_barrier(PIPE_ALL);
  // pto: %pto638
  __gm__ float* v928 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto638
  unsigned v929 = 606208;
  // pto: %pto638
  pto::Shape<1, 1, 1, 1, 8192> v930 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto638
  pto::Stride<131072, 131072, 131072, 131072, 1> v931 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto638
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v932 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v928 + v929, v930, v931);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v932);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto639
  float v933 = v816.GetValue(v46);
  // pto: %pto640
  int32_t v934 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto641
  bool v935 = v933 != v933 || v926 != v926;
  // pto: %pto641
  bool v936 = (v933 == v933 && v926 == v926) && v933 > v926;
  // pto: %pto644
  float v937 = v936 ? v933 : v926;
  // pto: %pto643, %pto645
  int32_t v938 = v936 ? (int32_t) ((uint32_t) v934 + (uint32_t) v34) : v927;
  pipe_barrier(PIPE_ALL);
  // pto: %pto646
  __gm__ float* v939 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto646
  unsigned v940 = 614400;
  // pto: %pto646
  pto::Shape<1, 1, 1, 1, 8192> v941 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto646
  pto::Stride<131072, 131072, 131072, 131072, 1> v942 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto646
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v943 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v939 + v940, v941, v942);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v943);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto647
  float v944 = v816.GetValue(v46);
  // pto: %pto648
  int32_t v945 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto649
  bool v946 = v944 != v944 || v937 != v937;
  // pto: %pto649
  bool v947 = (v944 == v944 && v937 == v937) && v944 > v937;
  // pto: %pto652
  float v948 = v947 ? v944 : v937;
  // pto: %pto651, %pto653
  int32_t v949 = v947 ? (int32_t) ((uint32_t) v945 + (uint32_t) v33) : v938;
  pipe_barrier(PIPE_ALL);
  // pto: %pto654
  __gm__ float* v950 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto654
  unsigned v951 = 622592;
  // pto: %pto654
  pto::Shape<1, 1, 1, 1, 8192> v952 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto654
  pto::Stride<131072, 131072, 131072, 131072, 1> v953 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto654
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v954 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v950 + v951, v952, v953);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v954);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto655
  float v955 = v816.GetValue(v46);
  // pto: %pto656
  int32_t v956 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto657
  bool v957 = v955 != v955 || v948 != v948;
  // pto: %pto657
  bool v958 = (v955 == v955 && v948 == v948) && v955 > v948;
  // pto: %pto660
  float v959 = v958 ? v955 : v948;
  // pto: %pto659, %pto661
  int32_t v960 = v958 ? (int32_t) ((uint32_t) v956 + (uint32_t) v32) : v949;
  pipe_barrier(PIPE_ALL);
  // pto: %pto662
  __gm__ float* v961 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto662
  unsigned v962 = 630784;
  // pto: %pto662
  pto::Shape<1, 1, 1, 1, 8192> v963 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto662
  pto::Stride<131072, 131072, 131072, 131072, 1> v964 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto662
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v965 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v961 + v962, v963, v964);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v965);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto663
  float v966 = v816.GetValue(v46);
  // pto: %pto664
  int32_t v967 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto665
  bool v968 = v966 != v966 || v959 != v959;
  // pto: %pto665
  bool v969 = (v966 == v966 && v959 == v959) && v966 > v959;
  // pto: %pto668
  float v970 = v969 ? v966 : v959;
  // pto: %pto667, %pto669
  int32_t v971 = v969 ? (int32_t) ((uint32_t) v967 + (uint32_t) v31) : v960;
  pipe_barrier(PIPE_ALL);
  // pto: %pto670
  __gm__ float* v972 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto670
  unsigned v973 = 638976;
  // pto: %pto670
  pto::Shape<1, 1, 1, 1, 8192> v974 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto670
  pto::Stride<131072, 131072, 131072, 131072, 1> v975 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto670
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v976 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v972 + v973, v974, v975);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v976);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto671
  float v977 = v816.GetValue(v46);
  // pto: %pto672
  int32_t v978 = v814.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto673
  bool v979 = v977 != v977 || v970 != v970;
  // pto: %pto673
  bool v980 = (v977 == v977 && v970 == v970) && v977 > v970;
  // pto: %pto676
  float v981 = v980 ? v977 : v970;
  // pto: %pto675, %pto677
  int32_t v982 = v980 ? (int32_t) ((uint32_t) v978 + (uint32_t) v30) : v971;
  pipe_barrier(PIPE_ALL);
  // pto: %pto678
  __gm__ float* v983 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto678
  unsigned v984 = 647168;
  // pto: %pto678
  pto::Shape<1, 1, 1, 1, 8192> v985 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto678
  pto::Stride<131072, 131072, 131072, 131072, 1> v986 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto678
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v987 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v983 + v984, v985, v986);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v987);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v814, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v816, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto679
  float v988 = v816.GetValue(v46);
  // pto: %pto680
  int32_t v989 = v814.GetValue(v46);
  // pto: %pto681
  bool v990 = v988 != v988 || v981 != v981;
  // pto: %pto681, %pto683, %pto685
  int32_t v991 = (v988 == v988 && v981 == v981) && v988 > v981 ? (int32_t) ((uint32_t) v989 + (uint32_t) v29) : v982;
  pipe_barrier(PIPE_ALL);
  // pto: %pto686
  int64_t v992 = (int64_t) v991;
  v812.SetValue(v992, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  // pto: %pto688
  __gm__ int32_t* v993 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto688
  unsigned v994 = 4;
  // pto: %pto688
  pto::Shape<1, 1, 1, 1, 1> v995 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto688
  pto::Stride<1, 1, 1, 1, 1> v996 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto688
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v997 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v993 + v994, v995, v996);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v997, v812);
  // pto: %pto689
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v998;
  // pto: %pto689
  uint64_t v999 = (uint64_t) v11;
  TASSIGN(v998, v999);
  // pto: %pto690
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1000;
  // pto: %pto690
  uint64_t v1001 = (uint64_t) v10;
  TASSIGN(v1000, v1001);
  // pto: %pto691
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1002;
  // pto: %pto691
  uint64_t v1003 = (uint64_t) v9;
  TASSIGN(v1002, v1003);
  // pto: %pto695
  __gm__ float* v1004 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto695
  unsigned v1005 = 655360;
  // pto: %pto695
  pto::Shape<1, 1, 1, 1, 8192> v1006 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto695
  pto::Stride<131072, 131072, 131072, 131072, 1> v1007 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto695
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1008 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1004 + v1005, v1006, v1007);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1008);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto696
  float v1009 = v1002.GetValue(v46);
  // pto: %pto697
  int32_t v1010 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto698
  bool v1011 = v1009 != v1009 || v45 != v45;
  // pto: %pto698
  bool v1012 = (v1009 == v1009 && v45 == v45) && v1009 > v45;
  // pto: %pto701
  float v1013 = v1012 ? v1009 : v45;
  // pto: %pto702
  int32_t v1014 = v1012 ? v1010 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto703
  __gm__ float* v1015 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto703
  unsigned v1016 = 663552;
  // pto: %pto703
  pto::Shape<1, 1, 1, 1, 8192> v1017 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto703
  pto::Stride<131072, 131072, 131072, 131072, 1> v1018 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto703
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1019 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1015 + v1016, v1017, v1018);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1019);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto704
  float v1020 = v1002.GetValue(v46);
  // pto: %pto705
  int32_t v1021 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto706
  bool v1022 = v1020 != v1020 || v1013 != v1013;
  // pto: %pto706
  bool v1023 = (v1020 == v1020 && v1013 == v1013) && v1020 > v1013;
  // pto: %pto709
  float v1024 = v1023 ? v1020 : v1013;
  // pto: %pto708, %pto710
  int32_t v1025 = v1023 ? (int32_t) ((uint32_t) v1021 + (uint32_t) v43) : v1014;
  pipe_barrier(PIPE_ALL);
  // pto: %pto711
  __gm__ float* v1026 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto711
  unsigned v1027 = 671744;
  // pto: %pto711
  pto::Shape<1, 1, 1, 1, 8192> v1028 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto711
  pto::Stride<131072, 131072, 131072, 131072, 1> v1029 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto711
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1030 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1026 + v1027, v1028, v1029);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1030);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto712
  float v1031 = v1002.GetValue(v46);
  // pto: %pto713
  int32_t v1032 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto714
  bool v1033 = v1031 != v1031 || v1024 != v1024;
  // pto: %pto714
  bool v1034 = (v1031 == v1031 && v1024 == v1024) && v1031 > v1024;
  // pto: %pto717
  float v1035 = v1034 ? v1031 : v1024;
  // pto: %pto716, %pto718
  int32_t v1036 = v1034 ? (int32_t) ((uint32_t) v1032 + (uint32_t) v42) : v1025;
  pipe_barrier(PIPE_ALL);
  // pto: %pto719
  __gm__ float* v1037 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto719
  unsigned v1038 = 679936;
  // pto: %pto719
  pto::Shape<1, 1, 1, 1, 8192> v1039 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto719
  pto::Stride<131072, 131072, 131072, 131072, 1> v1040 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto719
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1041 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1037 + v1038, v1039, v1040);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1041);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto720
  float v1042 = v1002.GetValue(v46);
  // pto: %pto721
  int32_t v1043 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto722
  bool v1044 = v1042 != v1042 || v1035 != v1035;
  // pto: %pto722
  bool v1045 = (v1042 == v1042 && v1035 == v1035) && v1042 > v1035;
  // pto: %pto725
  float v1046 = v1045 ? v1042 : v1035;
  // pto: %pto724, %pto726
  int32_t v1047 = v1045 ? (int32_t) ((uint32_t) v1043 + (uint32_t) v41) : v1036;
  pipe_barrier(PIPE_ALL);
  // pto: %pto727
  __gm__ float* v1048 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto727
  unsigned v1049 = 688128;
  // pto: %pto727
  pto::Shape<1, 1, 1, 1, 8192> v1050 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto727
  pto::Stride<131072, 131072, 131072, 131072, 1> v1051 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto727
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1052 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1048 + v1049, v1050, v1051);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1052);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto728
  float v1053 = v1002.GetValue(v46);
  // pto: %pto729
  int32_t v1054 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto730
  bool v1055 = v1053 != v1053 || v1046 != v1046;
  // pto: %pto730
  bool v1056 = (v1053 == v1053 && v1046 == v1046) && v1053 > v1046;
  // pto: %pto733
  float v1057 = v1056 ? v1053 : v1046;
  // pto: %pto732, %pto734
  int32_t v1058 = v1056 ? (int32_t) ((uint32_t) v1054 + (uint32_t) v40) : v1047;
  pipe_barrier(PIPE_ALL);
  // pto: %pto735
  __gm__ float* v1059 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto735
  unsigned v1060 = 696320;
  // pto: %pto735
  pto::Shape<1, 1, 1, 1, 8192> v1061 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto735
  pto::Stride<131072, 131072, 131072, 131072, 1> v1062 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto735
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1063 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1059 + v1060, v1061, v1062);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1063);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto736
  float v1064 = v1002.GetValue(v46);
  // pto: %pto737
  int32_t v1065 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto738
  bool v1066 = v1064 != v1064 || v1057 != v1057;
  // pto: %pto738
  bool v1067 = (v1064 == v1064 && v1057 == v1057) && v1064 > v1057;
  // pto: %pto741
  float v1068 = v1067 ? v1064 : v1057;
  // pto: %pto740, %pto742
  int32_t v1069 = v1067 ? (int32_t) ((uint32_t) v1065 + (uint32_t) v39) : v1058;
  pipe_barrier(PIPE_ALL);
  // pto: %pto743
  __gm__ float* v1070 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto743
  unsigned v1071 = 704512;
  // pto: %pto743
  pto::Shape<1, 1, 1, 1, 8192> v1072 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto743
  pto::Stride<131072, 131072, 131072, 131072, 1> v1073 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto743
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1074 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1070 + v1071, v1072, v1073);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1074);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto744
  float v1075 = v1002.GetValue(v46);
  // pto: %pto745
  int32_t v1076 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto746
  bool v1077 = v1075 != v1075 || v1068 != v1068;
  // pto: %pto746
  bool v1078 = (v1075 == v1075 && v1068 == v1068) && v1075 > v1068;
  // pto: %pto749
  float v1079 = v1078 ? v1075 : v1068;
  // pto: %pto748, %pto750
  int32_t v1080 = v1078 ? (int32_t) ((uint32_t) v1076 + (uint32_t) v38) : v1069;
  pipe_barrier(PIPE_ALL);
  // pto: %pto751
  __gm__ float* v1081 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto751
  unsigned v1082 = 712704;
  // pto: %pto751
  pto::Shape<1, 1, 1, 1, 8192> v1083 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto751
  pto::Stride<131072, 131072, 131072, 131072, 1> v1084 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto751
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1085 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1081 + v1082, v1083, v1084);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1085);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto752
  float v1086 = v1002.GetValue(v46);
  // pto: %pto753
  int32_t v1087 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto754
  bool v1088 = v1086 != v1086 || v1079 != v1079;
  // pto: %pto754
  bool v1089 = (v1086 == v1086 && v1079 == v1079) && v1086 > v1079;
  // pto: %pto757
  float v1090 = v1089 ? v1086 : v1079;
  // pto: %pto756, %pto758
  int32_t v1091 = v1089 ? (int32_t) ((uint32_t) v1087 + (uint32_t) v37) : v1080;
  pipe_barrier(PIPE_ALL);
  // pto: %pto759
  __gm__ float* v1092 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto759
  unsigned v1093 = 720896;
  // pto: %pto759
  pto::Shape<1, 1, 1, 1, 8192> v1094 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto759
  pto::Stride<131072, 131072, 131072, 131072, 1> v1095 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto759
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1096 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1092 + v1093, v1094, v1095);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1096);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto760
  float v1097 = v1002.GetValue(v46);
  // pto: %pto761
  int32_t v1098 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto762
  bool v1099 = v1097 != v1097 || v1090 != v1090;
  // pto: %pto762
  bool v1100 = (v1097 == v1097 && v1090 == v1090) && v1097 > v1090;
  // pto: %pto765
  float v1101 = v1100 ? v1097 : v1090;
  // pto: %pto764, %pto766
  int32_t v1102 = v1100 ? (int32_t) ((uint32_t) v1098 + (uint32_t) v36) : v1091;
  pipe_barrier(PIPE_ALL);
  // pto: %pto767
  __gm__ float* v1103 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto767
  unsigned v1104 = 729088;
  // pto: %pto767
  pto::Shape<1, 1, 1, 1, 8192> v1105 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto767
  pto::Stride<131072, 131072, 131072, 131072, 1> v1106 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto767
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1107 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1103 + v1104, v1105, v1106);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1107);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto768
  float v1108 = v1002.GetValue(v46);
  // pto: %pto769
  int32_t v1109 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto770
  bool v1110 = v1108 != v1108 || v1101 != v1101;
  // pto: %pto770
  bool v1111 = (v1108 == v1108 && v1101 == v1101) && v1108 > v1101;
  // pto: %pto773
  float v1112 = v1111 ? v1108 : v1101;
  // pto: %pto772, %pto774
  int32_t v1113 = v1111 ? (int32_t) ((uint32_t) v1109 + (uint32_t) v35) : v1102;
  pipe_barrier(PIPE_ALL);
  // pto: %pto775
  __gm__ float* v1114 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto775
  unsigned v1115 = 737280;
  // pto: %pto775
  pto::Shape<1, 1, 1, 1, 8192> v1116 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto775
  pto::Stride<131072, 131072, 131072, 131072, 1> v1117 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto775
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1118 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1114 + v1115, v1116, v1117);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1118);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto776
  float v1119 = v1002.GetValue(v46);
  // pto: %pto777
  int32_t v1120 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto778
  bool v1121 = v1119 != v1119 || v1112 != v1112;
  // pto: %pto778
  bool v1122 = (v1119 == v1119 && v1112 == v1112) && v1119 > v1112;
  // pto: %pto781
  float v1123 = v1122 ? v1119 : v1112;
  // pto: %pto780, %pto782
  int32_t v1124 = v1122 ? (int32_t) ((uint32_t) v1120 + (uint32_t) v34) : v1113;
  pipe_barrier(PIPE_ALL);
  // pto: %pto783
  __gm__ float* v1125 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto783
  unsigned v1126 = 745472;
  // pto: %pto783
  pto::Shape<1, 1, 1, 1, 8192> v1127 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto783
  pto::Stride<131072, 131072, 131072, 131072, 1> v1128 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto783
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1129 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1125 + v1126, v1127, v1128);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1129);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto784
  float v1130 = v1002.GetValue(v46);
  // pto: %pto785
  int32_t v1131 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto786
  bool v1132 = v1130 != v1130 || v1123 != v1123;
  // pto: %pto786
  bool v1133 = (v1130 == v1130 && v1123 == v1123) && v1130 > v1123;
  // pto: %pto789
  float v1134 = v1133 ? v1130 : v1123;
  // pto: %pto788, %pto790
  int32_t v1135 = v1133 ? (int32_t) ((uint32_t) v1131 + (uint32_t) v33) : v1124;
  pipe_barrier(PIPE_ALL);
  // pto: %pto791
  __gm__ float* v1136 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto791
  unsigned v1137 = 753664;
  // pto: %pto791
  pto::Shape<1, 1, 1, 1, 8192> v1138 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto791
  pto::Stride<131072, 131072, 131072, 131072, 1> v1139 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto791
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1140 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1136 + v1137, v1138, v1139);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1140);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto792
  float v1141 = v1002.GetValue(v46);
  // pto: %pto793
  int32_t v1142 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto794
  bool v1143 = v1141 != v1141 || v1134 != v1134;
  // pto: %pto794
  bool v1144 = (v1141 == v1141 && v1134 == v1134) && v1141 > v1134;
  // pto: %pto797
  float v1145 = v1144 ? v1141 : v1134;
  // pto: %pto796, %pto798
  int32_t v1146 = v1144 ? (int32_t) ((uint32_t) v1142 + (uint32_t) v32) : v1135;
  pipe_barrier(PIPE_ALL);
  // pto: %pto799
  __gm__ float* v1147 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto799
  unsigned v1148 = 761856;
  // pto: %pto799
  pto::Shape<1, 1, 1, 1, 8192> v1149 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto799
  pto::Stride<131072, 131072, 131072, 131072, 1> v1150 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto799
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1151 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1147 + v1148, v1149, v1150);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1151);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto800
  float v1152 = v1002.GetValue(v46);
  // pto: %pto801
  int32_t v1153 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto802
  bool v1154 = v1152 != v1152 || v1145 != v1145;
  // pto: %pto802
  bool v1155 = (v1152 == v1152 && v1145 == v1145) && v1152 > v1145;
  // pto: %pto805
  float v1156 = v1155 ? v1152 : v1145;
  // pto: %pto804, %pto806
  int32_t v1157 = v1155 ? (int32_t) ((uint32_t) v1153 + (uint32_t) v31) : v1146;
  pipe_barrier(PIPE_ALL);
  // pto: %pto807
  __gm__ float* v1158 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto807
  unsigned v1159 = 770048;
  // pto: %pto807
  pto::Shape<1, 1, 1, 1, 8192> v1160 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto807
  pto::Stride<131072, 131072, 131072, 131072, 1> v1161 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto807
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1162 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1158 + v1159, v1160, v1161);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1162);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto808
  float v1163 = v1002.GetValue(v46);
  // pto: %pto809
  int32_t v1164 = v1000.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto810
  bool v1165 = v1163 != v1163 || v1156 != v1156;
  // pto: %pto810
  bool v1166 = (v1163 == v1163 && v1156 == v1156) && v1163 > v1156;
  // pto: %pto813
  float v1167 = v1166 ? v1163 : v1156;
  // pto: %pto812, %pto814
  int32_t v1168 = v1166 ? (int32_t) ((uint32_t) v1164 + (uint32_t) v30) : v1157;
  pipe_barrier(PIPE_ALL);
  // pto: %pto815
  __gm__ float* v1169 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto815
  unsigned v1170 = 778240;
  // pto: %pto815
  pto::Shape<1, 1, 1, 1, 8192> v1171 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto815
  pto::Stride<131072, 131072, 131072, 131072, 1> v1172 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto815
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1173 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1169 + v1170, v1171, v1172);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1173);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1000, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1002, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto816
  float v1174 = v1002.GetValue(v46);
  // pto: %pto817
  int32_t v1175 = v1000.GetValue(v46);
  // pto: %pto818
  bool v1176 = v1174 != v1174 || v1167 != v1167;
  // pto: %pto818, %pto820, %pto822
  int32_t v1177 = (v1174 == v1174 && v1167 == v1167) && v1174 > v1167 ? (int32_t) ((uint32_t) v1175 + (uint32_t) v29) : v1168;
  pipe_barrier(PIPE_ALL);
  // pto: %pto823
  int64_t v1178 = (int64_t) v1177;
  v998.SetValue(v1178, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  // pto: %pto825
  __gm__ int32_t* v1179 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto825
  unsigned v1180 = 5;
  // pto: %pto825
  pto::Shape<1, 1, 1, 1, 1> v1181 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto825
  pto::Stride<1, 1, 1, 1, 1> v1182 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto825
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1183 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1179 + v1180, v1181, v1182);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1183, v998);
  // pto: %pto826
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1184;
  // pto: %pto826
  uint64_t v1185 = (uint64_t) v8;
  TASSIGN(v1184, v1185);
  // pto: %pto827
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1186;
  // pto: %pto827
  uint64_t v1187 = (uint64_t) v7;
  TASSIGN(v1186, v1187);
  // pto: %pto828
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1188;
  // pto: %pto828
  uint64_t v1189 = (uint64_t) v6;
  TASSIGN(v1188, v1189);
  // pto: %pto832
  __gm__ float* v1190 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto832
  unsigned v1191 = 786432;
  // pto: %pto832
  pto::Shape<1, 1, 1, 1, 8192> v1192 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto832
  pto::Stride<131072, 131072, 131072, 131072, 1> v1193 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto832
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1194 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1190 + v1191, v1192, v1193);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1194);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto833
  float v1195 = v1188.GetValue(v46);
  // pto: %pto834
  int32_t v1196 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto835
  bool v1197 = v1195 != v1195 || v45 != v45;
  // pto: %pto835
  bool v1198 = (v1195 == v1195 && v45 == v45) && v1195 > v45;
  // pto: %pto838
  float v1199 = v1198 ? v1195 : v45;
  // pto: %pto839
  int32_t v1200 = v1198 ? v1196 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto840
  __gm__ float* v1201 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto840
  unsigned v1202 = 794624;
  // pto: %pto840
  pto::Shape<1, 1, 1, 1, 8192> v1203 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto840
  pto::Stride<131072, 131072, 131072, 131072, 1> v1204 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto840
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1205 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1201 + v1202, v1203, v1204);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1205);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto841
  float v1206 = v1188.GetValue(v46);
  // pto: %pto842
  int32_t v1207 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto843
  bool v1208 = v1206 != v1206 || v1199 != v1199;
  // pto: %pto843
  bool v1209 = (v1206 == v1206 && v1199 == v1199) && v1206 > v1199;
  // pto: %pto846
  float v1210 = v1209 ? v1206 : v1199;
  // pto: %pto845, %pto847
  int32_t v1211 = v1209 ? (int32_t) ((uint32_t) v1207 + (uint32_t) v43) : v1200;
  pipe_barrier(PIPE_ALL);
  // pto: %pto848
  __gm__ float* v1212 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto848
  unsigned v1213 = 802816;
  // pto: %pto848
  pto::Shape<1, 1, 1, 1, 8192> v1214 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto848
  pto::Stride<131072, 131072, 131072, 131072, 1> v1215 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto848
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1216 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1212 + v1213, v1214, v1215);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1216);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto849
  float v1217 = v1188.GetValue(v46);
  // pto: %pto850
  int32_t v1218 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto851
  bool v1219 = v1217 != v1217 || v1210 != v1210;
  // pto: %pto851
  bool v1220 = (v1217 == v1217 && v1210 == v1210) && v1217 > v1210;
  // pto: %pto854
  float v1221 = v1220 ? v1217 : v1210;
  // pto: %pto853, %pto855
  int32_t v1222 = v1220 ? (int32_t) ((uint32_t) v1218 + (uint32_t) v42) : v1211;
  pipe_barrier(PIPE_ALL);
  // pto: %pto856
  __gm__ float* v1223 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto856
  unsigned v1224 = 811008;
  // pto: %pto856
  pto::Shape<1, 1, 1, 1, 8192> v1225 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto856
  pto::Stride<131072, 131072, 131072, 131072, 1> v1226 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto856
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1227 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1223 + v1224, v1225, v1226);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1227);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto857
  float v1228 = v1188.GetValue(v46);
  // pto: %pto858
  int32_t v1229 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto859
  bool v1230 = v1228 != v1228 || v1221 != v1221;
  // pto: %pto859
  bool v1231 = (v1228 == v1228 && v1221 == v1221) && v1228 > v1221;
  // pto: %pto862
  float v1232 = v1231 ? v1228 : v1221;
  // pto: %pto861, %pto863
  int32_t v1233 = v1231 ? (int32_t) ((uint32_t) v1229 + (uint32_t) v41) : v1222;
  pipe_barrier(PIPE_ALL);
  // pto: %pto864
  __gm__ float* v1234 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto864
  unsigned v1235 = 819200;
  // pto: %pto864
  pto::Shape<1, 1, 1, 1, 8192> v1236 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto864
  pto::Stride<131072, 131072, 131072, 131072, 1> v1237 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto864
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1238 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1234 + v1235, v1236, v1237);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1238);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto865
  float v1239 = v1188.GetValue(v46);
  // pto: %pto866
  int32_t v1240 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto867
  bool v1241 = v1239 != v1239 || v1232 != v1232;
  // pto: %pto867
  bool v1242 = (v1239 == v1239 && v1232 == v1232) && v1239 > v1232;
  // pto: %pto870
  float v1243 = v1242 ? v1239 : v1232;
  // pto: %pto869, %pto871
  int32_t v1244 = v1242 ? (int32_t) ((uint32_t) v1240 + (uint32_t) v40) : v1233;
  pipe_barrier(PIPE_ALL);
  // pto: %pto872
  __gm__ float* v1245 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto872
  unsigned v1246 = 827392;
  // pto: %pto872
  pto::Shape<1, 1, 1, 1, 8192> v1247 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto872
  pto::Stride<131072, 131072, 131072, 131072, 1> v1248 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto872
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1249 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1245 + v1246, v1247, v1248);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1249);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto873
  float v1250 = v1188.GetValue(v46);
  // pto: %pto874
  int32_t v1251 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto875
  bool v1252 = v1250 != v1250 || v1243 != v1243;
  // pto: %pto875
  bool v1253 = (v1250 == v1250 && v1243 == v1243) && v1250 > v1243;
  // pto: %pto878
  float v1254 = v1253 ? v1250 : v1243;
  // pto: %pto877, %pto879
  int32_t v1255 = v1253 ? (int32_t) ((uint32_t) v1251 + (uint32_t) v39) : v1244;
  pipe_barrier(PIPE_ALL);
  // pto: %pto880
  __gm__ float* v1256 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto880
  unsigned v1257 = 835584;
  // pto: %pto880
  pto::Shape<1, 1, 1, 1, 8192> v1258 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto880
  pto::Stride<131072, 131072, 131072, 131072, 1> v1259 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto880
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1260 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1256 + v1257, v1258, v1259);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1260);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto881
  float v1261 = v1188.GetValue(v46);
  // pto: %pto882
  int32_t v1262 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto883
  bool v1263 = v1261 != v1261 || v1254 != v1254;
  // pto: %pto883
  bool v1264 = (v1261 == v1261 && v1254 == v1254) && v1261 > v1254;
  // pto: %pto886
  float v1265 = v1264 ? v1261 : v1254;
  // pto: %pto885, %pto887
  int32_t v1266 = v1264 ? (int32_t) ((uint32_t) v1262 + (uint32_t) v38) : v1255;
  pipe_barrier(PIPE_ALL);
  // pto: %pto888
  __gm__ float* v1267 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto888
  unsigned v1268 = 843776;
  // pto: %pto888
  pto::Shape<1, 1, 1, 1, 8192> v1269 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto888
  pto::Stride<131072, 131072, 131072, 131072, 1> v1270 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto888
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1271 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1267 + v1268, v1269, v1270);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1271);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto889
  float v1272 = v1188.GetValue(v46);
  // pto: %pto890
  int32_t v1273 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto891
  bool v1274 = v1272 != v1272 || v1265 != v1265;
  // pto: %pto891
  bool v1275 = (v1272 == v1272 && v1265 == v1265) && v1272 > v1265;
  // pto: %pto894
  float v1276 = v1275 ? v1272 : v1265;
  // pto: %pto893, %pto895
  int32_t v1277 = v1275 ? (int32_t) ((uint32_t) v1273 + (uint32_t) v37) : v1266;
  pipe_barrier(PIPE_ALL);
  // pto: %pto896
  __gm__ float* v1278 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto896
  unsigned v1279 = 851968;
  // pto: %pto896
  pto::Shape<1, 1, 1, 1, 8192> v1280 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto896
  pto::Stride<131072, 131072, 131072, 131072, 1> v1281 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto896
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1282 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1278 + v1279, v1280, v1281);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1282);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto897
  float v1283 = v1188.GetValue(v46);
  // pto: %pto898
  int32_t v1284 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto899
  bool v1285 = v1283 != v1283 || v1276 != v1276;
  // pto: %pto899
  bool v1286 = (v1283 == v1283 && v1276 == v1276) && v1283 > v1276;
  // pto: %pto902
  float v1287 = v1286 ? v1283 : v1276;
  // pto: %pto901, %pto903
  int32_t v1288 = v1286 ? (int32_t) ((uint32_t) v1284 + (uint32_t) v36) : v1277;
  pipe_barrier(PIPE_ALL);
  // pto: %pto904
  __gm__ float* v1289 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto904
  unsigned v1290 = 860160;
  // pto: %pto904
  pto::Shape<1, 1, 1, 1, 8192> v1291 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto904
  pto::Stride<131072, 131072, 131072, 131072, 1> v1292 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto904
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1293 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1289 + v1290, v1291, v1292);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1293);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto905
  float v1294 = v1188.GetValue(v46);
  // pto: %pto906
  int32_t v1295 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto907
  bool v1296 = v1294 != v1294 || v1287 != v1287;
  // pto: %pto907
  bool v1297 = (v1294 == v1294 && v1287 == v1287) && v1294 > v1287;
  // pto: %pto910
  float v1298 = v1297 ? v1294 : v1287;
  // pto: %pto909, %pto911
  int32_t v1299 = v1297 ? (int32_t) ((uint32_t) v1295 + (uint32_t) v35) : v1288;
  pipe_barrier(PIPE_ALL);
  // pto: %pto912
  __gm__ float* v1300 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto912
  unsigned v1301 = 868352;
  // pto: %pto912
  pto::Shape<1, 1, 1, 1, 8192> v1302 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto912
  pto::Stride<131072, 131072, 131072, 131072, 1> v1303 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto912
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1304 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1300 + v1301, v1302, v1303);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1304);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto913
  float v1305 = v1188.GetValue(v46);
  // pto: %pto914
  int32_t v1306 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto915
  bool v1307 = v1305 != v1305 || v1298 != v1298;
  // pto: %pto915
  bool v1308 = (v1305 == v1305 && v1298 == v1298) && v1305 > v1298;
  // pto: %pto918
  float v1309 = v1308 ? v1305 : v1298;
  // pto: %pto917, %pto919
  int32_t v1310 = v1308 ? (int32_t) ((uint32_t) v1306 + (uint32_t) v34) : v1299;
  pipe_barrier(PIPE_ALL);
  // pto: %pto920
  __gm__ float* v1311 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto920
  unsigned v1312 = 876544;
  // pto: %pto920
  pto::Shape<1, 1, 1, 1, 8192> v1313 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto920
  pto::Stride<131072, 131072, 131072, 131072, 1> v1314 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto920
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1315 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1311 + v1312, v1313, v1314);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1315);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto921
  float v1316 = v1188.GetValue(v46);
  // pto: %pto922
  int32_t v1317 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto923
  bool v1318 = v1316 != v1316 || v1309 != v1309;
  // pto: %pto923
  bool v1319 = (v1316 == v1316 && v1309 == v1309) && v1316 > v1309;
  // pto: %pto926
  float v1320 = v1319 ? v1316 : v1309;
  // pto: %pto925, %pto927
  int32_t v1321 = v1319 ? (int32_t) ((uint32_t) v1317 + (uint32_t) v33) : v1310;
  pipe_barrier(PIPE_ALL);
  // pto: %pto928
  __gm__ float* v1322 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto928
  unsigned v1323 = 884736;
  // pto: %pto928
  pto::Shape<1, 1, 1, 1, 8192> v1324 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto928
  pto::Stride<131072, 131072, 131072, 131072, 1> v1325 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto928
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1326 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1322 + v1323, v1324, v1325);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1326);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto929
  float v1327 = v1188.GetValue(v46);
  // pto: %pto930
  int32_t v1328 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto931
  bool v1329 = v1327 != v1327 || v1320 != v1320;
  // pto: %pto931
  bool v1330 = (v1327 == v1327 && v1320 == v1320) && v1327 > v1320;
  // pto: %pto934
  float v1331 = v1330 ? v1327 : v1320;
  // pto: %pto933, %pto935
  int32_t v1332 = v1330 ? (int32_t) ((uint32_t) v1328 + (uint32_t) v32) : v1321;
  pipe_barrier(PIPE_ALL);
  // pto: %pto936
  __gm__ float* v1333 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto936
  unsigned v1334 = 892928;
  // pto: %pto936
  pto::Shape<1, 1, 1, 1, 8192> v1335 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto936
  pto::Stride<131072, 131072, 131072, 131072, 1> v1336 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto936
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1337 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1333 + v1334, v1335, v1336);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1337);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto937
  float v1338 = v1188.GetValue(v46);
  // pto: %pto938
  int32_t v1339 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto939
  bool v1340 = v1338 != v1338 || v1331 != v1331;
  // pto: %pto939
  bool v1341 = (v1338 == v1338 && v1331 == v1331) && v1338 > v1331;
  // pto: %pto942
  float v1342 = v1341 ? v1338 : v1331;
  // pto: %pto941, %pto943
  int32_t v1343 = v1341 ? (int32_t) ((uint32_t) v1339 + (uint32_t) v31) : v1332;
  pipe_barrier(PIPE_ALL);
  // pto: %pto944
  __gm__ float* v1344 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto944
  unsigned v1345 = 901120;
  // pto: %pto944
  pto::Shape<1, 1, 1, 1, 8192> v1346 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto944
  pto::Stride<131072, 131072, 131072, 131072, 1> v1347 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto944
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1348 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1344 + v1345, v1346, v1347);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1348);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto945
  float v1349 = v1188.GetValue(v46);
  // pto: %pto946
  int32_t v1350 = v1186.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto947
  bool v1351 = v1349 != v1349 || v1342 != v1342;
  // pto: %pto947
  bool v1352 = (v1349 == v1349 && v1342 == v1342) && v1349 > v1342;
  // pto: %pto950
  float v1353 = v1352 ? v1349 : v1342;
  // pto: %pto949, %pto951
  int32_t v1354 = v1352 ? (int32_t) ((uint32_t) v1350 + (uint32_t) v30) : v1343;
  pipe_barrier(PIPE_ALL);
  // pto: %pto952
  __gm__ float* v1355 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto952
  unsigned v1356 = 909312;
  // pto: %pto952
  pto::Shape<1, 1, 1, 1, 8192> v1357 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto952
  pto::Stride<131072, 131072, 131072, 131072, 1> v1358 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto952
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1359 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1355 + v1356, v1357, v1358);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1359);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1186, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1188, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto953
  float v1360 = v1188.GetValue(v46);
  // pto: %pto954
  int32_t v1361 = v1186.GetValue(v46);
  // pto: %pto955
  bool v1362 = v1360 != v1360 || v1353 != v1353;
  // pto: %pto955, %pto957, %pto959
  int32_t v1363 = (v1360 == v1360 && v1353 == v1353) && v1360 > v1353 ? (int32_t) ((uint32_t) v1361 + (uint32_t) v29) : v1354;
  pipe_barrier(PIPE_ALL);
  // pto: %pto960
  int64_t v1364 = (int64_t) v1363;
  v1184.SetValue(v1364, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
  // pto: %pto962
  __gm__ int32_t* v1365 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto962
  unsigned v1366 = 6;
  // pto: %pto962
  pto::Shape<1, 1, 1, 1, 1> v1367 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto962
  pto::Stride<1, 1, 1, 1, 1> v1368 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto962
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1369 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1365 + v1366, v1367, v1368);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1369, v1184);
  // pto: %pto963
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1370;
  // pto: %pto963
  uint64_t v1371 = (uint64_t) v5;
  TASSIGN(v1370, v1371);
  // pto: %pto964
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1372;
  // pto: %pto964
  uint64_t v1373 = (uint64_t) v4;
  TASSIGN(v1372, v1373);
  // pto: %pto965
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1374;
  // pto: %pto965
  uint64_t v1375 = (uint64_t) v3;
  TASSIGN(v1374, v1375);
  // pto: %pto969
  __gm__ float* v1376 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto969
  unsigned v1377 = 917504;
  // pto: %pto969
  pto::Shape<1, 1, 1, 1, 8192> v1378 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto969
  pto::Stride<131072, 131072, 131072, 131072, 1> v1379 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto969
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1380 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1376 + v1377, v1378, v1379);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1380);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto970
  float v1381 = v1374.GetValue(v46);
  // pto: %pto971
  int32_t v1382 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto972
  bool v1383 = v1381 != v1381 || v45 != v45;
  // pto: %pto972
  bool v1384 = (v1381 == v1381 && v45 == v45) && v1381 > v45;
  // pto: %pto975
  float v1385 = v1384 ? v1381 : v45;
  // pto: %pto976
  int32_t v1386 = v1384 ? v1382 : v44;
  pipe_barrier(PIPE_ALL);
  // pto: %pto977
  __gm__ float* v1387 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto977
  unsigned v1388 = 925696;
  // pto: %pto977
  pto::Shape<1, 1, 1, 1, 8192> v1389 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto977
  pto::Stride<131072, 131072, 131072, 131072, 1> v1390 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto977
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1391 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1387 + v1388, v1389, v1390);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1391);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto978
  float v1392 = v1374.GetValue(v46);
  // pto: %pto979
  int32_t v1393 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto980
  bool v1394 = v1392 != v1392 || v1385 != v1385;
  // pto: %pto980
  bool v1395 = (v1392 == v1392 && v1385 == v1385) && v1392 > v1385;
  // pto: %pto983
  float v1396 = v1395 ? v1392 : v1385;
  // pto: %pto982, %pto984
  int32_t v1397 = v1395 ? (int32_t) ((uint32_t) v1393 + (uint32_t) v43) : v1386;
  pipe_barrier(PIPE_ALL);
  // pto: %pto985
  __gm__ float* v1398 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto985
  unsigned v1399 = 933888;
  // pto: %pto985
  pto::Shape<1, 1, 1, 1, 8192> v1400 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto985
  pto::Stride<131072, 131072, 131072, 131072, 1> v1401 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto985
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1402 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1398 + v1399, v1400, v1401);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1402);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto986
  float v1403 = v1374.GetValue(v46);
  // pto: %pto987
  int32_t v1404 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto988
  bool v1405 = v1403 != v1403 || v1396 != v1396;
  // pto: %pto988
  bool v1406 = (v1403 == v1403 && v1396 == v1396) && v1403 > v1396;
  // pto: %pto991
  float v1407 = v1406 ? v1403 : v1396;
  // pto: %pto990, %pto992
  int32_t v1408 = v1406 ? (int32_t) ((uint32_t) v1404 + (uint32_t) v42) : v1397;
  pipe_barrier(PIPE_ALL);
  // pto: %pto993
  __gm__ float* v1409 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto993
  unsigned v1410 = 942080;
  // pto: %pto993
  pto::Shape<1, 1, 1, 1, 8192> v1411 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto993
  pto::Stride<131072, 131072, 131072, 131072, 1> v1412 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto993
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1413 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1409 + v1410, v1411, v1412);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1413);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto994
  float v1414 = v1374.GetValue(v46);
  // pto: %pto995
  int32_t v1415 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto996
  bool v1416 = v1414 != v1414 || v1407 != v1407;
  // pto: %pto996
  bool v1417 = (v1414 == v1414 && v1407 == v1407) && v1414 > v1407;
  // pto: %pto999
  float v1418 = v1417 ? v1414 : v1407;
  // pto: %pto998, %pto1000
  int32_t v1419 = v1417 ? (int32_t) ((uint32_t) v1415 + (uint32_t) v41) : v1408;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1001
  __gm__ float* v1420 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1001
  unsigned v1421 = 950272;
  // pto: %pto1001
  pto::Shape<1, 1, 1, 1, 8192> v1422 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1001
  pto::Stride<131072, 131072, 131072, 131072, 1> v1423 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1001
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1424 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1420 + v1421, v1422, v1423);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1424);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1002
  float v1425 = v1374.GetValue(v46);
  // pto: %pto1003
  int32_t v1426 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1004
  bool v1427 = v1425 != v1425 || v1418 != v1418;
  // pto: %pto1004
  bool v1428 = (v1425 == v1425 && v1418 == v1418) && v1425 > v1418;
  // pto: %pto1007
  float v1429 = v1428 ? v1425 : v1418;
  // pto: %pto1006, %pto1008
  int32_t v1430 = v1428 ? (int32_t) ((uint32_t) v1426 + (uint32_t) v40) : v1419;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1009
  __gm__ float* v1431 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1009
  unsigned v1432 = 958464;
  // pto: %pto1009
  pto::Shape<1, 1, 1, 1, 8192> v1433 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1009
  pto::Stride<131072, 131072, 131072, 131072, 1> v1434 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1009
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1435 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1431 + v1432, v1433, v1434);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1435);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1010
  float v1436 = v1374.GetValue(v46);
  // pto: %pto1011
  int32_t v1437 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1012
  bool v1438 = v1436 != v1436 || v1429 != v1429;
  // pto: %pto1012
  bool v1439 = (v1436 == v1436 && v1429 == v1429) && v1436 > v1429;
  // pto: %pto1015
  float v1440 = v1439 ? v1436 : v1429;
  // pto: %pto1014, %pto1016
  int32_t v1441 = v1439 ? (int32_t) ((uint32_t) v1437 + (uint32_t) v39) : v1430;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1017
  __gm__ float* v1442 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1017
  unsigned v1443 = 966656;
  // pto: %pto1017
  pto::Shape<1, 1, 1, 1, 8192> v1444 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1017
  pto::Stride<131072, 131072, 131072, 131072, 1> v1445 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1017
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1446 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1442 + v1443, v1444, v1445);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1446);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1018
  float v1447 = v1374.GetValue(v46);
  // pto: %pto1019
  int32_t v1448 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1020
  bool v1449 = v1447 != v1447 || v1440 != v1440;
  // pto: %pto1020
  bool v1450 = (v1447 == v1447 && v1440 == v1440) && v1447 > v1440;
  // pto: %pto1023
  float v1451 = v1450 ? v1447 : v1440;
  // pto: %pto1022, %pto1024
  int32_t v1452 = v1450 ? (int32_t) ((uint32_t) v1448 + (uint32_t) v38) : v1441;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1025
  __gm__ float* v1453 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1025
  unsigned v1454 = 974848;
  // pto: %pto1025
  pto::Shape<1, 1, 1, 1, 8192> v1455 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1025
  pto::Stride<131072, 131072, 131072, 131072, 1> v1456 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1025
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1457 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1453 + v1454, v1455, v1456);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1457);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1026
  float v1458 = v1374.GetValue(v46);
  // pto: %pto1027
  int32_t v1459 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1028
  bool v1460 = v1458 != v1458 || v1451 != v1451;
  // pto: %pto1028
  bool v1461 = (v1458 == v1458 && v1451 == v1451) && v1458 > v1451;
  // pto: %pto1031
  float v1462 = v1461 ? v1458 : v1451;
  // pto: %pto1030, %pto1032
  int32_t v1463 = v1461 ? (int32_t) ((uint32_t) v1459 + (uint32_t) v37) : v1452;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1033
  __gm__ float* v1464 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1033
  unsigned v1465 = 983040;
  // pto: %pto1033
  pto::Shape<1, 1, 1, 1, 8192> v1466 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1033
  pto::Stride<131072, 131072, 131072, 131072, 1> v1467 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1033
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1468 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1464 + v1465, v1466, v1467);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1468);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1034
  float v1469 = v1374.GetValue(v46);
  // pto: %pto1035
  int32_t v1470 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1036
  bool v1471 = v1469 != v1469 || v1462 != v1462;
  // pto: %pto1036
  bool v1472 = (v1469 == v1469 && v1462 == v1462) && v1469 > v1462;
  // pto: %pto1039
  float v1473 = v1472 ? v1469 : v1462;
  // pto: %pto1038, %pto1040
  int32_t v1474 = v1472 ? (int32_t) ((uint32_t) v1470 + (uint32_t) v36) : v1463;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1041
  __gm__ float* v1475 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1041
  unsigned v1476 = 991232;
  // pto: %pto1041
  pto::Shape<1, 1, 1, 1, 8192> v1477 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1041
  pto::Stride<131072, 131072, 131072, 131072, 1> v1478 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1041
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1479 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1475 + v1476, v1477, v1478);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1479);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1042
  float v1480 = v1374.GetValue(v46);
  // pto: %pto1043
  int32_t v1481 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1044
  bool v1482 = v1480 != v1480 || v1473 != v1473;
  // pto: %pto1044
  bool v1483 = (v1480 == v1480 && v1473 == v1473) && v1480 > v1473;
  // pto: %pto1047
  float v1484 = v1483 ? v1480 : v1473;
  // pto: %pto1046, %pto1048
  int32_t v1485 = v1483 ? (int32_t) ((uint32_t) v1481 + (uint32_t) v35) : v1474;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1049
  __gm__ float* v1486 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1049
  unsigned v1487 = 999424;
  // pto: %pto1049
  pto::Shape<1, 1, 1, 1, 8192> v1488 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1049
  pto::Stride<131072, 131072, 131072, 131072, 1> v1489 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1049
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1490 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1486 + v1487, v1488, v1489);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1490);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1050
  float v1491 = v1374.GetValue(v46);
  // pto: %pto1051
  int32_t v1492 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1052
  bool v1493 = v1491 != v1491 || v1484 != v1484;
  // pto: %pto1052
  bool v1494 = (v1491 == v1491 && v1484 == v1484) && v1491 > v1484;
  // pto: %pto1055
  float v1495 = v1494 ? v1491 : v1484;
  // pto: %pto1054, %pto1056
  int32_t v1496 = v1494 ? (int32_t) ((uint32_t) v1492 + (uint32_t) v34) : v1485;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1057
  __gm__ float* v1497 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1057
  unsigned v1498 = 1007616;
  // pto: %pto1057
  pto::Shape<1, 1, 1, 1, 8192> v1499 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1057
  pto::Stride<131072, 131072, 131072, 131072, 1> v1500 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1057
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1501 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1497 + v1498, v1499, v1500);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1501);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1058
  float v1502 = v1374.GetValue(v46);
  // pto: %pto1059
  int32_t v1503 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1060
  bool v1504 = v1502 != v1502 || v1495 != v1495;
  // pto: %pto1060
  bool v1505 = (v1502 == v1502 && v1495 == v1495) && v1502 > v1495;
  // pto: %pto1063
  float v1506 = v1505 ? v1502 : v1495;
  // pto: %pto1062, %pto1064
  int32_t v1507 = v1505 ? (int32_t) ((uint32_t) v1503 + (uint32_t) v33) : v1496;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1065
  __gm__ float* v1508 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1065
  unsigned v1509 = 1015808;
  // pto: %pto1065
  pto::Shape<1, 1, 1, 1, 8192> v1510 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1065
  pto::Stride<131072, 131072, 131072, 131072, 1> v1511 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1065
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1512 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1508 + v1509, v1510, v1511);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1512);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1066
  float v1513 = v1374.GetValue(v46);
  // pto: %pto1067
  int32_t v1514 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1068
  bool v1515 = v1513 != v1513 || v1506 != v1506;
  // pto: %pto1068
  bool v1516 = (v1513 == v1513 && v1506 == v1506) && v1513 > v1506;
  // pto: %pto1071
  float v1517 = v1516 ? v1513 : v1506;
  // pto: %pto1070, %pto1072
  int32_t v1518 = v1516 ? (int32_t) ((uint32_t) v1514 + (uint32_t) v32) : v1507;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1073
  __gm__ float* v1519 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1073
  unsigned v1520 = 1024000;
  // pto: %pto1073
  pto::Shape<1, 1, 1, 1, 8192> v1521 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1073
  pto::Stride<131072, 131072, 131072, 131072, 1> v1522 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1073
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1523 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1519 + v1520, v1521, v1522);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1523);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1074
  float v1524 = v1374.GetValue(v46);
  // pto: %pto1075
  int32_t v1525 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1076
  bool v1526 = v1524 != v1524 || v1517 != v1517;
  // pto: %pto1076
  bool v1527 = (v1524 == v1524 && v1517 == v1517) && v1524 > v1517;
  // pto: %pto1079
  float v1528 = v1527 ? v1524 : v1517;
  // pto: %pto1078, %pto1080
  int32_t v1529 = v1527 ? (int32_t) ((uint32_t) v1525 + (uint32_t) v31) : v1518;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1081
  __gm__ float* v1530 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1081
  unsigned v1531 = 1032192;
  // pto: %pto1081
  pto::Shape<1, 1, 1, 1, 8192> v1532 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1081
  pto::Stride<131072, 131072, 131072, 131072, 1> v1533 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1081
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1534 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1530 + v1531, v1532, v1533);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1534);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1082
  float v1535 = v1374.GetValue(v46);
  // pto: %pto1083
  int32_t v1536 = v1372.GetValue(v46);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %pto1084
  bool v1537 = v1535 != v1535 || v1528 != v1528;
  // pto: %pto1084
  bool v1538 = (v1535 == v1535 && v1528 == v1528) && v1535 > v1528;
  // pto: %pto1087
  float v1539 = v1538 ? v1535 : v1528;
  // pto: %pto1086, %pto1088
  int32_t v1540 = v1538 ? (int32_t) ((uint32_t) v1536 + (uint32_t) v30) : v1529;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1089
  __gm__ float* v1541 = PTOAS__GLOBAL_TENSOR_DATA(v57);
  // pto: %pto1089
  unsigned v1542 = 1040384;
  // pto: %pto1089
  pto::Shape<1, 1, 1, 1, 8192> v1543 = pto::Shape<1, 1, 1, 1, 8192>();
  // pto: %pto1089
  pto::Stride<131072, 131072, 131072, 131072, 1> v1544 = pto::Stride<131072, 131072, 131072, 131072, 1>();
  // pto: %pto1089
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND> v1545 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8192>, pto::Stride<131072, 131072, 131072, 131072, 1>, pto::Layout::ND>(v1541 + v1542, v1543, v1544);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v66, v1545);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v66, v68);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v66, v68);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto1090
  float v1546 = v1374.GetValue(v46);
  // pto: %pto1091
  int32_t v1547 = v1372.GetValue(v46);
  // pto: %pto1092
  bool v1548 = v1546 != v1546 || v1539 != v1539;
  // pto: %pto1092, %pto1094, %pto1096
  int32_t v1549 = (v1546 == v1546 && v1539 == v1539) && v1546 > v1539 ? (int32_t) ((uint32_t) v1547 + (uint32_t) v29) : v1540;
  pipe_barrier(PIPE_ALL);
  // pto: %pto1097
  int64_t v1550 = (int64_t) v1549;
  v1370.SetValue(v1550, v28);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
  // pto: %pto1099
  __gm__ int32_t* v1551 = PTOAS__GLOBAL_TENSOR_DATA(v65);
  // pto: %pto1099
  unsigned v1552 = 7;
  // pto: %pto1099
  pto::Shape<1, 1, 1, 1, 1> v1553 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto1099
  pto::Stride<1, 1, 1, 1, 1> v1554 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto1099
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1555 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1551 + v1552, v1553, v1554);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1555, v1370);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}