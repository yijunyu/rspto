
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

static __aicore__ void glm53_kda_conv_8192(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9) {
  using T = float;
  const int64_t v10 = 114688;
  const int64_t v11 = 106496;
  const int64_t v12 = 98304;
  const int64_t v13 = 90112;
  const int64_t v14 = 81920;
  const int64_t v15 = 73728;
  const int64_t v16 = 65536;
  const int64_t v17 = 57344;
  const int64_t v18 = 49152;
  const int64_t v19 = 40960;
  const int64_t v20 = 32768;
  const int64_t v21 = 24576;
  const int64_t v22 = 16384;
  const int64_t v23 = 8192;
  const int64_t v24 = 0;
  const int64_t v25 = 0;
  const int64_t v26 = 1;
  const int64_t v27 = 2048;
  // pto: %c8192
  const int64_t v28 = 8192;
  // pto: %n_iters
  const int64_t v29 = 4;
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v30 = v25; v30 < v29; v30 += v26) {
    // pto: %n_off
    ;
    int64_t v31 = (int64_t) ((uint64_t) v30 * (uint64_t) v27);
    // pto: %pto0
    ;
    const int64_t v32 = 1;
    // pto: %pto0
    ;
    const int64_t v33 = 1;
    // pto: %pto0
    ;
    const int64_t v34 = 1;
    // pto: %pto0
    ;
    int64_t v35 = v26 * v28;
    // pto: %pto0
    ;
    int64_t v36 = v34 * v35;
    // pto: %pto0
    ;
    pto::Shape<1, 1, 1, -1, -1> v37 = pto::Shape<1, 1, 1, -1, -1>(v32, v33, v34, v26, v28);
    // pto: %pto0
    ;
    pto::Stride<-1, -1, -1, -1, -1> v38 = pto::Stride<-1, -1, -1, -1, -1>(v33 * v36, v36, v35, v28, v26);
    // pto: %pto0
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v39 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v37, v38);
    // pto: %pto1
    ;
    __gm__ float* v40 = PTOAS__GLOBAL_TENSOR_DATA(v39);
    // pto: %pto1
    ;
    const int64_t v41 = 0;
    // pto: %pto1
    ;
    pto::Shape<1, 1, 1, 1, 2048> v42 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto1
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v43 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto1
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v40 + (v41 + v31), v42, v43);
    // pto: %pto2
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v45;
    // pto: %pto2
    ;
    uint64_t v46 = (uint64_t) v24;
    TASSIGN(v45, v46);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v45, v44);
    // pto: %pto3
    ;
    const int64_t v47 = 1;
    // pto: %pto3
    ;
    const int64_t v48 = 1;
    // pto: %pto3
    ;
    const int64_t v49 = 1;
    // pto: %pto3
    ;
    int64_t v50 = v26 * v28;
    // pto: %pto3
    ;
    int64_t v51 = v49 * v50;
    // pto: %pto3
    ;
    pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v26, v28);
    // pto: %pto3
    ;
    pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v28, v26);
    // pto: %pto3
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v52, v53);
    // pto: %pto4
    ;
    __gm__ float* v55 = PTOAS__GLOBAL_TENSOR_DATA(v54);
    // pto: %pto4
    ;
    const int64_t v56 = 0;
    // pto: %pto4
    ;
    pto::Shape<1, 1, 1, 1, 2048> v57 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto4
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v58 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto4
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v59 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v55 + (v56 + v31), v57, v58);
    // pto: %pto5
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60;
    // pto: %pto5
    ;
    uint64_t v61 = (uint64_t) v23;
    TASSIGN(v60, v61);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    TLOAD(v60, v59);
    // pto: %pto6
    ;
    const int64_t v62 = 1;
    // pto: %pto6
    ;
    const int64_t v63 = 1;
    // pto: %pto6
    ;
    const int64_t v64 = 1;
    // pto: %pto6
    ;
    int64_t v65 = v26 * v28;
    // pto: %pto6
    ;
    int64_t v66 = v64 * v65;
    // pto: %pto6
    ;
    pto::Shape<1, 1, 1, -1, -1> v67 = pto::Shape<1, 1, 1, -1, -1>(v62, v63, v64, v26, v28);
    // pto: %pto6
    ;
    pto::Stride<-1, -1, -1, -1, -1> v68 = pto::Stride<-1, -1, -1, -1, -1>(v63 * v66, v66, v65, v28, v26);
    // pto: %pto6
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v69 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v67, v68);
    // pto: %pto7
    ;
    __gm__ float* v70 = PTOAS__GLOBAL_TENSOR_DATA(v69);
    // pto: %pto7
    ;
    const int64_t v71 = 0;
    // pto: %pto7
    ;
    pto::Shape<1, 1, 1, 1, 2048> v72 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto7
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v73 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto7
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v74 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v70 + (v71 + v31), v72, v73);
    // pto: %pto8
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
    // pto: %pto8
    ;
    uint64_t v76 = (uint64_t) v22;
    TASSIGN(v75, v76);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    TLOAD(v75, v74);
    // pto: %pto9
    ;
    const int64_t v77 = 1;
    // pto: %pto9
    ;
    const int64_t v78 = 1;
    // pto: %pto9
    ;
    const int64_t v79 = 1;
    // pto: %pto9
    ;
    int64_t v80 = v26 * v28;
    // pto: %pto9
    ;
    int64_t v81 = v79 * v80;
    // pto: %pto9
    ;
    pto::Shape<1, 1, 1, -1, -1> v82 = pto::Shape<1, 1, 1, -1, -1>(v77, v78, v79, v26, v28);
    // pto: %pto9
    ;
    pto::Stride<-1, -1, -1, -1, -1> v83 = pto::Stride<-1, -1, -1, -1, -1>(v78 * v81, v81, v80, v28, v26);
    // pto: %pto9
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v84 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v82, v83);
    // pto: %pto10
    ;
    __gm__ float* v85 = PTOAS__GLOBAL_TENSOR_DATA(v84);
    // pto: %pto10
    ;
    const int64_t v86 = 0;
    // pto: %pto10
    ;
    pto::Shape<1, 1, 1, 1, 2048> v87 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto10
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v88 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto10
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v89 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v85 + (v86 + v31), v87, v88);
    // pto: %pto11
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v90;
    // pto: %pto11
    ;
    uint64_t v91 = (uint64_t) v21;
    TASSIGN(v90, v91);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    TLOAD(v90, v89);
    // pto: %pto12
    ;
    const int64_t v92 = 1;
    // pto: %pto12
    ;
    const int64_t v93 = 1;
    // pto: %pto12
    ;
    const int64_t v94 = 1;
    // pto: %pto12
    ;
    int64_t v95 = v26 * v28;
    // pto: %pto12
    ;
    int64_t v96 = v94 * v95;
    // pto: %pto12
    ;
    pto::Shape<1, 1, 1, -1, -1> v97 = pto::Shape<1, 1, 1, -1, -1>(v92, v93, v94, v26, v28);
    // pto: %pto12
    ;
    pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v93 * v96, v96, v95, v28, v26);
    // pto: %pto12
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v99 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v97, v98);
    // pto: %pto13
    ;
    __gm__ float* v100 = PTOAS__GLOBAL_TENSOR_DATA(v99);
    // pto: %pto13
    ;
    const int64_t v101 = 0;
    // pto: %pto13
    ;
    pto::Shape<1, 1, 1, 1, 2048> v102 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto13
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v103 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto13
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v104 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v100 + (v101 + v31), v102, v103);
    // pto: %pto14
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v105;
    // pto: %pto14
    ;
    uint64_t v106 = (uint64_t) v20;
    TASSIGN(v105, v106);
    TLOAD(v105, v104);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto15
    ;
    const int64_t v107 = 1;
    // pto: %pto15
    ;
    const int64_t v108 = 1;
    // pto: %pto15
    ;
    const int64_t v109 = 1;
    // pto: %pto15
    ;
    int64_t v110 = v26 * v28;
    // pto: %pto15
    ;
    int64_t v111 = v109 * v110;
    // pto: %pto15
    ;
    pto::Shape<1, 1, 1, -1, -1> v112 = pto::Shape<1, 1, 1, -1, -1>(v107, v108, v109, v26, v28);
    // pto: %pto15
    ;
    pto::Stride<-1, -1, -1, -1, -1> v113 = pto::Stride<-1, -1, -1, -1, -1>(v108 * v111, v111, v110, v28, v26);
    // pto: %pto15
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v114 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v112, v113);
    // pto: %pto16
    ;
    __gm__ float* v115 = PTOAS__GLOBAL_TENSOR_DATA(v114);
    // pto: %pto16
    ;
    const int64_t v116 = 0;
    // pto: %pto16
    ;
    pto::Shape<1, 1, 1, 1, 2048> v117 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto16
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v118 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto16
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v119 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v115 + (v116 + v31), v117, v118);
    // pto: %pto17
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v120;
    // pto: %pto17
    ;
    uint64_t v121 = (uint64_t) v19;
    TASSIGN(v120, v121);
    TLOAD(v120, v119);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %pto18
    ;
    const int64_t v122 = 1;
    // pto: %pto18
    ;
    const int64_t v123 = 1;
    // pto: %pto18
    ;
    const int64_t v124 = 1;
    // pto: %pto18
    ;
    int64_t v125 = v26 * v28;
    // pto: %pto18
    ;
    int64_t v126 = v124 * v125;
    // pto: %pto18
    ;
    pto::Shape<1, 1, 1, -1, -1> v127 = pto::Shape<1, 1, 1, -1, -1>(v122, v123, v124, v26, v28);
    // pto: %pto18
    ;
    pto::Stride<-1, -1, -1, -1, -1> v128 = pto::Stride<-1, -1, -1, -1, -1>(v123 * v126, v126, v125, v28, v26);
    // pto: %pto18
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v129 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v127, v128);
    // pto: %pto19
    ;
    __gm__ float* v130 = PTOAS__GLOBAL_TENSOR_DATA(v129);
    // pto: %pto19
    ;
    const int64_t v131 = 0;
    // pto: %pto19
    ;
    pto::Shape<1, 1, 1, 1, 2048> v132 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto19
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v133 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto19
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v134 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v130 + (v131 + v31), v132, v133);
    // pto: %pto20
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v135;
    // pto: %pto20
    ;
    uint64_t v136 = (uint64_t) v18;
    TASSIGN(v135, v136);
    TLOAD(v135, v134);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    // pto: %pto21
    ;
    const int64_t v137 = 1;
    // pto: %pto21
    ;
    const int64_t v138 = 1;
    // pto: %pto21
    ;
    const int64_t v139 = 1;
    // pto: %pto21
    ;
    int64_t v140 = v26 * v28;
    // pto: %pto21
    ;
    int64_t v141 = v139 * v140;
    // pto: %pto21
    ;
    pto::Shape<1, 1, 1, -1, -1> v142 = pto::Shape<1, 1, 1, -1, -1>(v137, v138, v139, v26, v28);
    // pto: %pto21
    ;
    pto::Stride<-1, -1, -1, -1, -1> v143 = pto::Stride<-1, -1, -1, -1, -1>(v138 * v141, v141, v140, v28, v26);
    // pto: %pto21
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v144 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v142, v143);
    // pto: %pto22
    ;
    __gm__ float* v145 = PTOAS__GLOBAL_TENSOR_DATA(v144);
    // pto: %pto22
    ;
    const int64_t v146 = 0;
    // pto: %pto22
    ;
    pto::Shape<1, 1, 1, 1, 2048> v147 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto22
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v148 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto22
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v149 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v145 + (v146 + v31), v147, v148);
    // pto: %pto23
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v150;
    // pto: %pto23
    ;
    uint64_t v151 = (uint64_t) v17;
    TASSIGN(v150, v151);
    TLOAD(v150, v149);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    // pto: %pto24
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v152;
    // pto: %pto24
    ;
    uint64_t v153 = (uint64_t) v16;
    TASSIGN(v152, v153);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TMUL(v152, v45, v105);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    // pto: %pto25
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v154;
    // pto: %pto25
    ;
    uint64_t v155 = (uint64_t) v15;
    TASSIGN(v154, v155);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMUL(v154, v60, v120);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    // pto: %pto26
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v156;
    // pto: %pto26
    ;
    uint64_t v157 = (uint64_t) v14;
    TASSIGN(v156, v157);
    pipe_barrier(PIPE_V);
    TADD(v156, v152, v154);
    // pto: %pto27
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v158;
    // pto: %pto27
    ;
    uint64_t v159 = (uint64_t) v13;
    TASSIGN(v158, v159);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    TMUL(v158, v75, v135);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    // pto: %pto28
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v160;
    // pto: %pto28
    ;
    uint64_t v161 = (uint64_t) v12;
    TASSIGN(v160, v161);
    pipe_barrier(PIPE_V);
    TADD(v160, v156, v158);
    // pto: %pto29
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v162;
    // pto: %pto29
    ;
    uint64_t v163 = (uint64_t) v11;
    TASSIGN(v162, v163);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    TMUL(v162, v90, v150);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    // pto: %pto30
    ;
    Tile<TileType::Vec, float, 1, 2048, BLayout::RowMajor, 1, 2048, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v164;
    // pto: %pto30
    ;
    uint64_t v165 = (uint64_t) v10;
    TASSIGN(v164, v165);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TADD(v164, v160, v162);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto31
    ;
    const int64_t v166 = 1;
    // pto: %pto31
    ;
    const int64_t v167 = 1;
    // pto: %pto31
    ;
    const int64_t v168 = 1;
    // pto: %pto31
    ;
    int64_t v169 = v26 * v28;
    // pto: %pto31
    ;
    int64_t v170 = v168 * v169;
    // pto: %pto31
    ;
    pto::Shape<1, 1, 1, -1, -1> v171 = pto::Shape<1, 1, 1, -1, -1>(v166, v167, v168, v26, v28);
    // pto: %pto31
    ;
    pto::Stride<-1, -1, -1, -1, -1> v172 = pto::Stride<-1, -1, -1, -1, -1>(v167 * v170, v170, v169, v28, v26);
    // pto: %pto31
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v173 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v171, v172);
    // pto: %pto32
    ;
    __gm__ float* v174 = PTOAS__GLOBAL_TENSOR_DATA(v173);
    // pto: %pto32
    ;
    const int64_t v175 = 0;
    // pto: %pto32
    ;
    pto::Shape<1, 1, 1, 1, 2048> v176 = pto::Shape<1, 1, 1, 1, 2048>();
    // pto: %pto32
    ;
    pto::Stride<8192, 8192, 8192, 8192, 1> v177 = pto::Stride<8192, 8192, 8192, 8192, 1>();
    // pto: %pto32
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND> v178 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 2048>, pto::Stride<8192, 8192, 8192, 8192, 1>, pto::Layout::ND>(v174 + (v175 + v31), v176, v177);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v178, v164);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}