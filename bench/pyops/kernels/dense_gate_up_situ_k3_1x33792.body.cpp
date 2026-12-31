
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

static __aicore__ void k3_dense_situ(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 129024;
  const int64_t v5 = 122880;
  const int64_t v6 = 116736;
  const int64_t v7 = 110592;
  const int64_t v8 = 104448;
  const int64_t v9 = 98304;
  const int64_t v10 = 92160;
  const int64_t v11 = 86016;
  const int64_t v12 = 79872;
  const int64_t v13 = 73728;
  const int64_t v14 = 67584;
  const int64_t v15 = 61440;
  const int64_t v16 = 55296;
  const int64_t v17 = 49152;
  const int64_t v18 = 43008;
  const int64_t v19 = 36864;
  const int64_t v20 = 30720;
  const int64_t v21 = 24576;
  const int64_t v22 = 18432;
  const int64_t v23 = 12288;
  const int64_t v24 = 6144;
  const int64_t v25 = 0;
  const float v26 = 100.0f;
  const float v27 = -0.0799999982f;
  const float v28 = -0.5f;
  const float v29 = -1.0f;
  const float v30 = 1.0f;
  const float v31 = 0.0f;
  const int64_t v32 = 0;
  const int64_t v33 = 1;
  const int64_t v34 = 1536;
  // pto: %c33792
  const int64_t v35 = 33792;
  // pto: %n_iters
  const int64_t v36 = 22;
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  for (int64_t v37 = v32; v37 < v36; v37 += v33) {
    // pto: %n_off
    ;
    int64_t v38 = (int64_t) ((uint64_t) v37 * (uint64_t) v34);
    // pto: %pto0
    ;
    const int64_t v39 = 1;
    // pto: %pto0
    ;
    const int64_t v40 = 1;
    // pto: %pto0
    ;
    const int64_t v41 = 1;
    // pto: %pto0
    ;
    int64_t v42 = v33 * v35;
    // pto: %pto0
    ;
    int64_t v43 = v41 * v42;
    // pto: %pto0
    ;
    pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v33, v35);
    // pto: %pto0
    ;
    pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v35, v33);
    // pto: %pto0
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v44, v45);
    // pto: %pto1
    ;
    __gm__ float* v47 = PTOAS__GLOBAL_TENSOR_DATA(v46);
    // pto: %pto1
    ;
    const int64_t v48 = 0;
    // pto: %pto1
    ;
    pto::Shape<1, 1, 1, 1, 1536> v49 = pto::Shape<1, 1, 1, 1, 1536>();
    // pto: %pto1
    ;
    pto::Stride<33792, 33792, 33792, 33792, 1> v50 = pto::Stride<33792, 33792, 33792, 33792, 1>();
    // pto: %pto1
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND>(v47 + (v48 + v38), v49, v50);
    // pto: %pto2
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v52;
    // pto: %pto2
    ;
    uint64_t v53 = (uint64_t) v25;
    TASSIGN(v52, v53);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v52, v51);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto3
    ;
    const int64_t v54 = 1;
    // pto: %pto3
    ;
    const int64_t v55 = 1;
    // pto: %pto3
    ;
    const int64_t v56 = 1;
    // pto: %pto3
    ;
    int64_t v57 = v33 * v35;
    // pto: %pto3
    ;
    int64_t v58 = v56 * v57;
    // pto: %pto3
    ;
    pto::Shape<1, 1, 1, -1, -1> v59 = pto::Shape<1, 1, 1, -1, -1>(v54, v55, v56, v33, v35);
    // pto: %pto3
    ;
    pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v55 * v58, v58, v57, v35, v33);
    // pto: %pto3
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v59, v60);
    // pto: %pto4
    ;
    __gm__ float* v62 = PTOAS__GLOBAL_TENSOR_DATA(v61);
    // pto: %pto4
    ;
    const int64_t v63 = 0;
    // pto: %pto4
    ;
    pto::Shape<1, 1, 1, 1, 1536> v64 = pto::Shape<1, 1, 1, 1, 1536>();
    // pto: %pto4
    ;
    pto::Stride<33792, 33792, 33792, 33792, 1> v65 = pto::Stride<33792, 33792, 33792, 33792, 1>();
    // pto: %pto4
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND> v66 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND>(v62 + (v63 + v38), v64, v65);
    // pto: %pto5
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67;
    // pto: %pto5
    ;
    uint64_t v68 = (uint64_t) v24;
    TASSIGN(v67, v68);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    TLOAD(v67, v66);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %pto7
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69;
    // pto: %pto7
    ;
    uint64_t v70 = (uint64_t) v23;
    TASSIGN(v69, v70);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TMULS(v69, v52, v31);
    // pto: %pto8
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71;
    // pto: %pto8
    ;
    uint64_t v72 = (uint64_t) v22;
    TASSIGN(v71, v72);
    pipe_barrier(PIPE_V);
    TEXP(v71, v69);
    // pto: %pto10
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73;
    // pto: %pto10
    ;
    uint64_t v74 = (uint64_t) v21;
    TASSIGN(v73, v74);
    pipe_barrier(PIPE_V);
    TADDS(v73, v71, v30);
    // pto: %pto12
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75;
    // pto: %pto12
    ;
    uint64_t v76 = (uint64_t) v20;
    TASSIGN(v75, v76);
    TMULS(v75, v52, v29);
    // pto: %pto13
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77;
    // pto: %pto13
    ;
    uint64_t v78 = (uint64_t) v19;
    TASSIGN(v77, v78);
    pipe_barrier(PIPE_V);
    TEXP(v77, v75);
    // pto: %pto15
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79;
    // pto: %pto15
    ;
    uint64_t v80 = (uint64_t) v18;
    TASSIGN(v79, v80);
    pipe_barrier(PIPE_V);
    TADDS(v79, v77, v30);
    // pto: %pto16
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v81;
    // pto: %pto16
    ;
    uint64_t v82 = (uint64_t) v17;
    TASSIGN(v81, v82);
    pipe_barrier(PIPE_V);
    TDIV(v81, v71, v79);
    // pto: %pto18
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v83;
    // pto: %pto18
    ;
    uint64_t v84 = (uint64_t) v16;
    TASSIGN(v83, v84);
    TMULS(v83, v52, v28);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    // pto: %pto19
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v85;
    // pto: %pto19
    ;
    uint64_t v86 = (uint64_t) v15;
    TASSIGN(v85, v86);
    pipe_barrier(PIPE_V);
    TEXP(v85, v83);
    // pto: %pto21
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v87;
    // pto: %pto21
    ;
    uint64_t v88 = (uint64_t) v14;
    TASSIGN(v87, v88);
    pipe_barrier(PIPE_V);
    TADDS(v87, v85, v30);
    // pto: %pto22
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v89;
    // pto: %pto22
    ;
    uint64_t v90 = (uint64_t) v13;
    TASSIGN(v89, v90);
    pipe_barrier(PIPE_V);
    TDIV(v89, v73, v87);
    // pto: %pto24
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v91;
    // pto: %pto24
    ;
    uint64_t v92 = (uint64_t) v12;
    TASSIGN(v91, v92);
    pipe_barrier(PIPE_V);
    TSUBS(v91, v89, v30);
    // pto: %pto25
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v93;
    // pto: %pto25
    ;
    uint64_t v94 = (uint64_t) v11;
    TASSIGN(v93, v94);
    pipe_barrier(PIPE_V);
    TMUL(v93, v91, v81);
    // pto: %pto27
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v95;
    // pto: %pto27
    ;
    uint64_t v96 = (uint64_t) v10;
    TASSIGN(v95, v96);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMULS(v95, v67, v27);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    // pto: %pto28
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v97;
    // pto: %pto28
    ;
    uint64_t v98 = (uint64_t) v9;
    TASSIGN(v97, v98);
    pipe_barrier(PIPE_V);
    TEXP(v97, v95);
    // pto: %pto30
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v99;
    // pto: %pto30
    ;
    uint64_t v100 = (uint64_t) v8;
    TASSIGN(v99, v100);
    pipe_barrier(PIPE_V);
    TADDS(v99, v97, v30);
    // pto: %pto31
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v101;
    // pto: %pto31
    ;
    uint64_t v102 = (uint64_t) v7;
    TASSIGN(v101, v102);
    pipe_barrier(PIPE_V);
    TDIV(v101, v73, v99);
    // pto: %pto33
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v103;
    // pto: %pto33
    ;
    uint64_t v104 = (uint64_t) v6;
    TASSIGN(v103, v104);
    pipe_barrier(PIPE_V);
    TSUBS(v103, v101, v30);
    // pto: %pto34
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v105;
    // pto: %pto34
    ;
    uint64_t v106 = (uint64_t) v5;
    TASSIGN(v105, v106);
    pipe_barrier(PIPE_V);
    TMUL(v105, v93, v103);
    // pto: %pto36
    ;
    Tile<TileType::Vec, float, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v107;
    // pto: %pto36
    ;
    uint64_t v108 = (uint64_t) v4;
    TASSIGN(v107, v108);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TMULS(v107, v105, v26);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto37
    ;
    const int64_t v109 = 1;
    // pto: %pto37
    ;
    const int64_t v110 = 1;
    // pto: %pto37
    ;
    const int64_t v111 = 1;
    // pto: %pto37
    ;
    int64_t v112 = v33 * v35;
    // pto: %pto37
    ;
    int64_t v113 = v111 * v112;
    // pto: %pto37
    ;
    pto::Shape<1, 1, 1, -1, -1> v114 = pto::Shape<1, 1, 1, -1, -1>(v109, v110, v111, v33, v35);
    // pto: %pto37
    ;
    pto::Stride<-1, -1, -1, -1, -1> v115 = pto::Stride<-1, -1, -1, -1, -1>(v110 * v113, v113, v112, v35, v33);
    // pto: %pto37
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v116 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v114, v115);
    // pto: %pto38
    ;
    __gm__ float* v117 = PTOAS__GLOBAL_TENSOR_DATA(v116);
    // pto: %pto38
    ;
    const int64_t v118 = 0;
    // pto: %pto38
    ;
    pto::Shape<1, 1, 1, 1, 1536> v119 = pto::Shape<1, 1, 1, 1, 1536>();
    // pto: %pto38
    ;
    pto::Stride<33792, 33792, 33792, 33792, 1> v120 = pto::Stride<33792, 33792, 33792, 33792, 1>();
    // pto: %pto38
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND> v121 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<33792, 33792, 33792, 33792, 1>, pto::Layout::ND>(v117 + (v118 + v38), v119, v120);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v121, v107);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}