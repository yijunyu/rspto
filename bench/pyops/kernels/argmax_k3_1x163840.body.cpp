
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

static __aicore__ void k3_argmax_163840(__gm__ float* v1, __gm__ int32_t* v2) {
  using T = float;
  const int64_t v3 = 167680;
  const int64_t v4 = 167424;
  const int64_t v5 = 167168;
  const int64_t v6 = 166912;
  const int64_t v7 = 166656;
  const int64_t v8 = 166400;
  const int64_t v9 = 166144;
  const int64_t v10 = 165888;
  const int64_t v11 = 165632;
  const int64_t v12 = 165376;
  const int64_t v13 = 165120;
  const int64_t v14 = 164864;
  const int64_t v15 = 164608;
  const int64_t v16 = 164352;
  const int64_t v17 = 164096;
  const int64_t v18 = 163840;
  const int64_t v19 = 81920;
  const int64_t v20 = 167936;
  const int64_t v21 = 0;
  const int32_t v22 = 143360;
  const int32_t v23 = 122880;
  const int32_t v24 = 102400;
  const int32_t v25 = 81920;
  const int32_t v26 = 61440;
  const int32_t v27 = 40960;
  const int32_t v28 = 20480;
  const int32_t v29 = 0;
  const float v30 = -3.39999995E+38f;
  const int64_t v31 = 0;
  // pto: %c1
  const int64_t v32 = 1;
  // pto: %c163840
  const int64_t v33 = 163840;
  // pto: %pto0
  const int64_t v34 = 1;
  // pto: %pto0
  const int64_t v35 = 1;
  // pto: %pto0
  const int64_t v36 = 1;
  // pto: %pto0
  int64_t v37 = v32 * v33;
  // pto: %pto0
  int64_t v38 = v36 * v37;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v39 = pto::Shape<1, 1, 1, -1, -1>(v34, v35, v36, v32, v33);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v40 = pto::Stride<-1, -1, -1, -1, -1>(v35 * v38, v38, v37, v33, v32);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v41 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v39, v40);
  // pto: %pto1
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v42;
  // pto: %pto1
  uint64_t v43 = (uint64_t) v20;
  TASSIGN(v42, v43);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 20480, BLayout::RowMajor, 1, 20480, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v44;
  // pto: %pto2
  uint64_t v45 = (uint64_t) v19;
  TASSIGN(v44, v45);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 20480, BLayout::RowMajor, 1, 20480, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v46;
  // pto: %pto3
  uint64_t v47 = (uint64_t) v21;
  TASSIGN(v46, v47);
  // pto: %pto4
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48;
  // pto: %pto4
  uint64_t v49 = (uint64_t) v18;
  TASSIGN(v48, v49);
  // pto: %pto5
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v50;
  // pto: %pto5
  uint64_t v51 = (uint64_t) v17;
  TASSIGN(v50, v51);
  // pto: %pto6
  __gm__ float* v52 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto6
  pto::Shape<1, 1, 1, 1, 20480> v53 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto6
  pto::Stride<163840, 163840, 163840, 163840, 1> v54 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v55 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v52, v53, v54);
  TLOAD(v44, v55);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v48, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v50, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto7
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v56;
  // pto: %pto7
  uint64_t v57 = (uint64_t) v16;
  TASSIGN(v56, v57);
  // pto: %pto8
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v58;
  // pto: %pto8
  uint64_t v59 = (uint64_t) v15;
  TASSIGN(v58, v59);
  // pto: %pto9
  __gm__ float* v60 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto9
  unsigned v61 = 20480;
  // pto: %pto9
  pto::Shape<1, 1, 1, 1, 20480> v62 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto9
  pto::Stride<163840, 163840, 163840, 163840, 1> v63 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v60 + v61, v62, v63);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v44, v64);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TROWARGMAX(v56, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v58, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto10
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v65;
  // pto: %pto10
  uint64_t v66 = (uint64_t) v14;
  TASSIGN(v65, v66);
  // pto: %pto11
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
  // pto: %pto11
  uint64_t v68 = (uint64_t) v13;
  TASSIGN(v67, v68);
  // pto: %pto12
  __gm__ float* v69 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto12
  unsigned v70 = 40960;
  // pto: %pto12
  pto::Shape<1, 1, 1, 1, 20480> v71 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto12
  pto::Stride<163840, 163840, 163840, 163840, 1> v72 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto12
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v73 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v69 + v70, v71, v72);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v44, v73);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TROWARGMAX(v65, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v67, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto13
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
  // pto: %pto13
  uint64_t v75 = (uint64_t) v12;
  TASSIGN(v74, v75);
  // pto: %pto14
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto14
  uint64_t v77 = (uint64_t) v11;
  TASSIGN(v76, v77);
  // pto: %pto15
  __gm__ float* v78 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto15
  unsigned v79 = 61440;
  // pto: %pto15
  pto::Shape<1, 1, 1, 1, 20480> v80 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto15
  pto::Stride<163840, 163840, 163840, 163840, 1> v81 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v78 + v79, v80, v81);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v44, v82);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TROWARGMAX(v74, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v76, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto16
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v83;
  // pto: %pto16
  uint64_t v84 = (uint64_t) v10;
  TASSIGN(v83, v84);
  // pto: %pto17
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v85;
  // pto: %pto17
  uint64_t v86 = (uint64_t) v9;
  TASSIGN(v85, v86);
  // pto: %pto18
  __gm__ float* v87 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto18
  unsigned v88 = 81920;
  // pto: %pto18
  pto::Shape<1, 1, 1, 1, 20480> v89 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto18
  pto::Stride<163840, 163840, 163840, 163840, 1> v90 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v87 + v88, v89, v90);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v44, v91);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TROWARGMAX(v83, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v85, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto19
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v92;
  // pto: %pto19
  uint64_t v93 = (uint64_t) v8;
  TASSIGN(v92, v93);
  // pto: %pto20
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v94;
  // pto: %pto20
  uint64_t v95 = (uint64_t) v7;
  TASSIGN(v94, v95);
  // pto: %pto21
  __gm__ float* v96 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto21
  unsigned v97 = 102400;
  // pto: %pto21
  pto::Shape<1, 1, 1, 1, 20480> v98 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto21
  pto::Stride<163840, 163840, 163840, 163840, 1> v99 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v100 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v96 + v97, v98, v99);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v44, v100);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TROWARGMAX(v92, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v94, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto22
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v101;
  // pto: %pto22
  uint64_t v102 = (uint64_t) v6;
  TASSIGN(v101, v102);
  // pto: %pto23
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v103;
  // pto: %pto23
  uint64_t v104 = (uint64_t) v5;
  TASSIGN(v103, v104);
  // pto: %pto24
  __gm__ float* v105 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto24
  unsigned v106 = 122880;
  // pto: %pto24
  pto::Shape<1, 1, 1, 1, 20480> v107 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto24
  pto::Stride<163840, 163840, 163840, 163840, 1> v108 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto24
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v105 + v106, v107, v108);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v44, v109);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TROWARGMAX(v101, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v103, v44, v46);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto25
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v110;
  // pto: %pto25
  uint64_t v111 = (uint64_t) v4;
  TASSIGN(v110, v111);
  // pto: %pto26
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v112;
  // pto: %pto26
  uint64_t v113 = (uint64_t) v3;
  TASSIGN(v112, v113);
  // pto: %pto27
  __gm__ float* v114 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  // pto: %pto27
  unsigned v115 = 143360;
  // pto: %pto27
  pto::Shape<1, 1, 1, 1, 20480> v116 = pto::Shape<1, 1, 1, 1, 20480>();
  // pto: %pto27
  pto::Stride<163840, 163840, 163840, 163840, 1> v117 = pto::Stride<163840, 163840, 163840, 163840, 1>();
  // pto: %pto27
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND> v118 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 20480>, pto::Stride<163840, 163840, 163840, 163840, 1>, pto::Layout::ND>(v114 + v115, v116, v117);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v44, v118);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  TROWARGMAX(v110, v44, v46);
  pipe_barrier(PIPE_V);
  TROWMAX(v112, v44, v46);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto32
  float v119 = v50.GetValue(v31);
  // pto: %pto33
  int32_t v120 = v48.GetValue(v31);
  // pto: %pto34
  bool v121 = v119 != v119 || v30 != v30;
  // pto: %pto34
  bool v122 = (v119 == v119 && v30 == v30) && v119 > v30;
  // pto: %pto37
  float v123 = v122 ? v119 : v30;
  // pto: %pto38
  int32_t v124 = v122 ? v120 : v29;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto39
  float v125 = v58.GetValue(v31);
  // pto: %pto40
  int32_t v126 = v56.GetValue(v31);
  // pto: %pto41
  bool v127 = v125 != v125 || v123 != v123;
  // pto: %pto41
  bool v128 = (v125 == v125 && v123 == v123) && v125 > v123;
  // pto: %pto44
  float v129 = v128 ? v125 : v123;
  // pto: %pto43, %pto45
  int32_t v130 = v128 ? (int32_t) ((uint32_t) v126 + (uint32_t) v28) : v124;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto46
  float v131 = v67.GetValue(v31);
  // pto: %pto47
  int32_t v132 = v65.GetValue(v31);
  // pto: %pto48
  bool v133 = v131 != v131 || v129 != v129;
  // pto: %pto48
  bool v134 = (v131 == v131 && v129 == v129) && v131 > v129;
  // pto: %pto51
  float v135 = v134 ? v131 : v129;
  // pto: %pto50, %pto52
  int32_t v136 = v134 ? (int32_t) ((uint32_t) v132 + (uint32_t) v27) : v130;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto53
  float v137 = v76.GetValue(v31);
  // pto: %pto54
  int32_t v138 = v74.GetValue(v31);
  // pto: %pto55
  bool v139 = v137 != v137 || v135 != v135;
  // pto: %pto55
  bool v140 = (v137 == v137 && v135 == v135) && v137 > v135;
  // pto: %pto58
  float v141 = v140 ? v137 : v135;
  // pto: %pto57, %pto59
  int32_t v142 = v140 ? (int32_t) ((uint32_t) v138 + (uint32_t) v26) : v136;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto60
  float v143 = v85.GetValue(v31);
  // pto: %pto61
  int32_t v144 = v83.GetValue(v31);
  // pto: %pto62
  bool v145 = v143 != v143 || v141 != v141;
  // pto: %pto62
  bool v146 = (v143 == v143 && v141 == v141) && v143 > v141;
  // pto: %pto65
  float v147 = v146 ? v143 : v141;
  // pto: %pto64, %pto66
  int32_t v148 = v146 ? (int32_t) ((uint32_t) v144 + (uint32_t) v25) : v142;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto67
  float v149 = v94.GetValue(v31);
  // pto: %pto68
  int32_t v150 = v92.GetValue(v31);
  // pto: %pto69
  bool v151 = v149 != v149 || v147 != v147;
  // pto: %pto69
  bool v152 = (v149 == v149 && v147 == v147) && v149 > v147;
  // pto: %pto72
  float v153 = v152 ? v149 : v147;
  // pto: %pto71, %pto73
  int32_t v154 = v152 ? (int32_t) ((uint32_t) v150 + (uint32_t) v24) : v148;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto74
  float v155 = v103.GetValue(v31);
  // pto: %pto75
  int32_t v156 = v101.GetValue(v31);
  // pto: %pto76
  bool v157 = v155 != v155 || v153 != v153;
  // pto: %pto76
  bool v158 = (v155 == v155 && v153 == v153) && v155 > v153;
  // pto: %pto79
  float v159 = v158 ? v155 : v153;
  // pto: %pto78, %pto80
  int32_t v160 = v158 ? (int32_t) ((uint32_t) v156 + (uint32_t) v23) : v154;
  pipe_barrier(PIPE_ALL);
  // pto: %pto81
  float v161 = v112.GetValue(v31);
  // pto: %pto82
  int32_t v162 = v110.GetValue(v31);
  // pto: %pto83
  bool v163 = v161 != v161 || v159 != v159;
  // pto: %pto83, %pto85, %pto87
  int32_t v164 = (v161 == v161 && v159 == v159) && v161 > v159 ? (int32_t) ((uint32_t) v162 + (uint32_t) v22) : v160;
  // pto: %pto88
  int64_t v165 = (int64_t) v164;
  v42.SetValue(v165, v21);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  // pto: %pto90
  const int64_t v166 = 1;
  // pto: %pto90
  const int64_t v167 = 1;
  // pto: %pto90
  const int64_t v168 = 1;
  // pto: %pto90
  int64_t v169 = v32 * v32;
  // pto: %pto90
  int64_t v170 = v168 * v169;
  // pto: %pto90
  pto::Shape<1, 1, 1, -1, -1> v171 = pto::Shape<1, 1, 1, -1, -1>(v166, v167, v168, v32, v32);
  // pto: %pto90
  pto::Stride<-1, -1, -1, -1, -1> v172 = pto::Stride<-1, -1, -1, -1, -1>(v167 * v170, v170, v169, v32, v32);
  // pto: %pto90
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v173 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v171, v172);
  // pto: %pto91
  __gm__ int32_t* v174 = PTOAS__GLOBAL_TENSOR_DATA(v173);
  // pto: %pto91
  pto::Shape<1, 1, 1, 1, 1> v175 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto91
  pto::Stride<1, 1, 1, 1, 1> v176 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto91
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v177 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v174, v175, v176);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  TSTORE(v177, v42);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}