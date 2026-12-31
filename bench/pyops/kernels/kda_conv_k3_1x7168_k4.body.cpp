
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

static __aicore__ void k3_kda_conv_7168(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9) {
  using T = float;
  const int64_t v10 = 143360;
  const int64_t v11 = 114688;
  const int64_t v12 = 86016;
  const int64_t v13 = 57344;
  const int64_t v14 = 28672;
  const int64_t v15 = 0;
  // pto: %c1
  const int64_t v16 = 1;
  // pto: %c7168
  const int64_t v17 = 7168;
  // pto: %pto0
  const int64_t v18 = 1;
  // pto: %pto0
  const int64_t v19 = 1;
  // pto: %pto0
  const int64_t v20 = 1;
  // pto: %pto0
  int64_t v21 = v16 * v17;
  // pto: %pto0
  int64_t v22 = v20 * v21;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v23 = pto::Shape<1, 1, 1, -1, -1>(v18, v19, v20, v16, v17);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v24 = pto::Stride<-1, -1, -1, -1, -1>(v19 * v22, v22, v21, v17, v16);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v25 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v23, v24);
  // pto: %pto1
  __gm__ float* v26 = PTOAS__GLOBAL_TENSOR_DATA(v25);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 7168> v27 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto1
  pto::Stride<7168, 7168, 7168, 7168, 1> v28 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v29 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v26, v27, v28);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v30;
  // pto: %pto2
  uint64_t v31 = (uint64_t) v15;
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
  pto::Stride<-1, -1, -1, -1, -1> v38 = pto::Stride<-1, -1, -1, -1, -1>(v33 * v36, v36, v35, v17, v16);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v39 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v37, v38);
  // pto: %pto4
  __gm__ float* v40 = PTOAS__GLOBAL_TENSOR_DATA(v39);
  // pto: %pto4
  pto::Shape<1, 1, 1, 1, 7168> v41 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto4
  pto::Stride<7168, 7168, 7168, 7168, 1> v42 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto4
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v43 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v40, v41, v42);
  // pto: %pto5
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v44;
  // pto: %pto5
  uint64_t v45 = (uint64_t) v14;
  TASSIGN(v44, v45);
  TLOAD(v44, v43);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto6
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v46;
  // pto: %pto6
  uint64_t v47 = (uint64_t) v13;
  TASSIGN(v46, v47);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v46, v30, v44);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto7
  const int64_t v48 = 1;
  // pto: %pto7
  const int64_t v49 = 1;
  // pto: %pto7
  const int64_t v50 = 1;
  // pto: %pto7
  int64_t v51 = v16 * v17;
  // pto: %pto7
  int64_t v52 = v50 * v51;
  // pto: %pto7
  pto::Shape<1, 1, 1, -1, -1> v53 = pto::Shape<1, 1, 1, -1, -1>(v48, v49, v50, v16, v17);
  // pto: %pto7
  pto::Stride<-1, -1, -1, -1, -1> v54 = pto::Stride<-1, -1, -1, -1, -1>(v49 * v52, v52, v51, v17, v16);
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v55 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v53, v54);
  // pto: %pto8
  __gm__ float* v56 = PTOAS__GLOBAL_TENSOR_DATA(v55);
  // pto: %pto8
  pto::Shape<1, 1, 1, 1, 7168> v57 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto8
  pto::Stride<7168, 7168, 7168, 7168, 1> v58 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v59 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v56, v57, v58);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60;
  // pto: %pto9
  uint64_t v61 = (uint64_t) v12;
  TASSIGN(v60, v61);
  TLOAD(v60, v59);
  // pto: %pto10
  const int64_t v62 = 1;
  // pto: %pto10
  const int64_t v63 = 1;
  // pto: %pto10
  const int64_t v64 = 1;
  // pto: %pto10
  int64_t v65 = v16 * v17;
  // pto: %pto10
  int64_t v66 = v64 * v65;
  // pto: %pto10
  pto::Shape<1, 1, 1, -1, -1> v67 = pto::Shape<1, 1, 1, -1, -1>(v62, v63, v64, v16, v17);
  // pto: %pto10
  pto::Stride<-1, -1, -1, -1, -1> v68 = pto::Stride<-1, -1, -1, -1, -1>(v63 * v66, v66, v65, v17, v16);
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v69 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v67, v68);
  // pto: %pto11
  __gm__ float* v70 = PTOAS__GLOBAL_TENSOR_DATA(v69);
  // pto: %pto11
  pto::Shape<1, 1, 1, 1, 7168> v71 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto11
  pto::Stride<7168, 7168, 7168, 7168, 1> v72 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v73 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v70, v71, v72);
  // pto: %pto12
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
  // pto: %pto12
  uint64_t v75 = (uint64_t) v11;
  TASSIGN(v74, v75);
  TLOAD(v74, v73);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  // pto: %pto13
  Tile<TileType::Vec, float, 1, 7168, BLayout::RowMajor, 1, 7168, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto13
  uint64_t v77 = (uint64_t) v10;
  TASSIGN(v76, v77);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v76, v60, v74);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  pipe_barrier(PIPE_V);
  TADD(v44, v46, v76);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  // pto: %pto14
  const int64_t v78 = 1;
  // pto: %pto14
  const int64_t v79 = 1;
  // pto: %pto14
  const int64_t v80 = 1;
  // pto: %pto14
  int64_t v81 = v16 * v17;
  // pto: %pto14
  int64_t v82 = v80 * v81;
  // pto: %pto14
  pto::Shape<1, 1, 1, -1, -1> v83 = pto::Shape<1, 1, 1, -1, -1>(v78, v79, v80, v16, v17);
  // pto: %pto14
  pto::Stride<-1, -1, -1, -1, -1> v84 = pto::Stride<-1, -1, -1, -1, -1>(v79 * v82, v82, v81, v17, v16);
  // pto: %pto14
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v83, v84);
  // pto: %pto15
  __gm__ float* v86 = PTOAS__GLOBAL_TENSOR_DATA(v85);
  // pto: %pto15
  pto::Shape<1, 1, 1, 1, 7168> v87 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto15
  pto::Stride<7168, 7168, 7168, 7168, 1> v88 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto15
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v89 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v86, v87, v88);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v30, v89);
  // pto: %pto16
  const int64_t v90 = 1;
  // pto: %pto16
  const int64_t v91 = 1;
  // pto: %pto16
  const int64_t v92 = 1;
  // pto: %pto16
  int64_t v93 = v16 * v17;
  // pto: %pto16
  int64_t v94 = v92 * v93;
  // pto: %pto16
  pto::Shape<1, 1, 1, -1, -1> v95 = pto::Shape<1, 1, 1, -1, -1>(v90, v91, v92, v16, v17);
  // pto: %pto16
  pto::Stride<-1, -1, -1, -1, -1> v96 = pto::Stride<-1, -1, -1, -1, -1>(v91 * v94, v94, v93, v17, v16);
  // pto: %pto16
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v97 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v95, v96);
  // pto: %pto17
  __gm__ float* v98 = PTOAS__GLOBAL_TENSOR_DATA(v97);
  // pto: %pto17
  pto::Shape<1, 1, 1, 1, 7168> v99 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto17
  pto::Stride<7168, 7168, 7168, 7168, 1> v100 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto17
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v98, v99, v100);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v74, v101);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TMUL(v60, v30, v74);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  pipe_barrier(PIPE_V);
  TADD(v46, v44, v60);
  // pto: %pto18
  const int64_t v102 = 1;
  // pto: %pto18
  const int64_t v103 = 1;
  // pto: %pto18
  const int64_t v104 = 1;
  // pto: %pto18
  int64_t v105 = v16 * v17;
  // pto: %pto18
  int64_t v106 = v104 * v105;
  // pto: %pto18
  pto::Shape<1, 1, 1, -1, -1> v107 = pto::Shape<1, 1, 1, -1, -1>(v102, v103, v104, v16, v17);
  // pto: %pto18
  pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v103 * v106, v106, v105, v17, v16);
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v107, v108);
  // pto: %pto19
  __gm__ float* v110 = PTOAS__GLOBAL_TENSOR_DATA(v109);
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 7168> v111 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto19
  pto::Stride<7168, 7168, 7168, 7168, 1> v112 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v113 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v110, v111, v112);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v76, v113);
  // pto: %pto20
  const int64_t v114 = 1;
  // pto: %pto20
  const int64_t v115 = 1;
  // pto: %pto20
  const int64_t v116 = 1;
  // pto: %pto20
  int64_t v117 = v16 * v17;
  // pto: %pto20
  int64_t v118 = v116 * v117;
  // pto: %pto20
  pto::Shape<1, 1, 1, -1, -1> v119 = pto::Shape<1, 1, 1, -1, -1>(v114, v115, v116, v16, v17);
  // pto: %pto20
  pto::Stride<-1, -1, -1, -1, -1> v120 = pto::Stride<-1, -1, -1, -1, -1>(v115 * v118, v118, v117, v17, v16);
  // pto: %pto20
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v121 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v119, v120);
  // pto: %pto21
  __gm__ float* v122 = PTOAS__GLOBAL_TENSOR_DATA(v121);
  // pto: %pto21
  pto::Shape<1, 1, 1, 1, 7168> v123 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto21
  pto::Stride<7168, 7168, 7168, 7168, 1> v124 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto21
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v125 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v122, v123, v124);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v74, v125);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TMUL(v30, v76, v74);
  pipe_barrier(PIPE_V);
  TADD(v44, v46, v30);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %pto22
  const int64_t v126 = 1;
  // pto: %pto22
  const int64_t v127 = 1;
  // pto: %pto22
  const int64_t v128 = 1;
  // pto: %pto22
  int64_t v129 = v16 * v17;
  // pto: %pto22
  int64_t v130 = v128 * v129;
  // pto: %pto22
  pto::Shape<1, 1, 1, -1, -1> v131 = pto::Shape<1, 1, 1, -1, -1>(v126, v127, v128, v16, v17);
  // pto: %pto22
  pto::Stride<-1, -1, -1, -1, -1> v132 = pto::Stride<-1, -1, -1, -1, -1>(v127 * v130, v130, v129, v17, v16);
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v133 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v131, v132);
  // pto: %pto23
  __gm__ float* v134 = PTOAS__GLOBAL_TENSOR_DATA(v133);
  // pto: %pto23
  pto::Shape<1, 1, 1, 1, 7168> v135 = pto::Shape<1, 1, 1, 1, 7168>();
  // pto: %pto23
  pto::Stride<7168, 7168, 7168, 7168, 1> v136 = pto::Stride<7168, 7168, 7168, 7168, 1>();
  // pto: %pto23
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND> v137 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 7168>, pto::Stride<7168, 7168, 7168, 7168, 1>, pto::Layout::ND>(v134, v135, v136);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v137, v44);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}