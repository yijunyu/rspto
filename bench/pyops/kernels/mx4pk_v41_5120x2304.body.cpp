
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

static __aicore__ void bm_mx4pk_5120_2304(__gm__ int8_t* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 190464;
  const int64_t v6 = 187904;
  const int64_t v7 = 185344;
  const int64_t v8 = 182784;
  const int64_t v9 = 180224;
  const int64_t v10 = 177664;
  const int64_t v11 = 175104;
  const int64_t v12 = 172544;
  const int64_t v13 = 167424;
  const int64_t v14 = 164864;
  const int64_t v15 = 162304;
  const int64_t v16 = 159744;
  const int64_t v17 = 157184;
  const int64_t v18 = 154624;
  const int64_t v19 = 152064;
  const int64_t v20 = 149504;
  const int64_t v21 = 146944;
  const int64_t v22 = 144384;
  const int64_t v23 = 141824;
  const int64_t v24 = 169984;
  const int64_t v25 = 139264;
  const int64_t v26 = 136704;
  const int64_t v27 = 134144;
  const int64_t v28 = 131584;
  const int64_t v29 = 129024;
  const int64_t v30 = 88576;
  const int64_t v31 = 80896;
  const int64_t v32 = 75776;
  const int64_t v33 = 73216;
  const int64_t v34 = 70656;
  const int64_t v35 = 68096;
  const int64_t v36 = 65536;
  const int64_t v37 = 62976;
  const int64_t v38 = 60416;
  const int64_t v39 = 57856;
  const int64_t v40 = 55296;
  const int64_t v41 = 52736;
  const int64_t v42 = 50176;
  const int64_t v43 = 78336;
  const int64_t v44 = 45056;
  const int64_t v45 = 42496;
  const int64_t v46 = 39936;
  const int64_t v47 = 37376;
  const int64_t v48 = 34816;
  const int64_t v49 = 32256;
  const int64_t v50 = 29696;
  const int64_t v51 = 27136;
  const int64_t v52 = 24576;
  const int64_t v53 = 22016;
  const int64_t v54 = 19456;
  const int64_t v55 = 47616;
  const int64_t v56 = 16896;
  const int64_t v57 = 14336;
  const int64_t v58 = 11776;
  const int64_t v59 = 9216;
  const int64_t v60 = 6656;
  const int64_t v61 = 193024;
  const int64_t v62 = 5120;
  const int64_t v63 = 128768;
  const int64_t v64 = 128512;
  const int64_t v65 = 128256;
  const int64_t v66 = 128000;
  const int64_t v67 = 127744;
  const int64_t v68 = 127488;
  const int64_t v69 = 127232;
  const int64_t v70 = 121856;
  const int64_t v71 = 0;
  const int64_t v72 = 122112;
  const int64_t v73 = 116736;
  const int64_t v74 = 111616;
  const int64_t v75 = 106496;
  const int64_t v76 = 101376;
  const int64_t v77 = 96256;
  const int64_t v78 = 91136;
  const int64_t v79 = 83456;
  const int64_t v80 = 5376;
  const int16_t v81 = 1;
  const int16_t v82 = -2;
  const int16_t v83 = -6;
  const int16_t v84 = 0;
  const int16_t v85 = -4;
  const int16_t v86 = 3;
  const int16_t v87 = 7;
  const int16_t v88 = 4;
  const int16_t v89 = 15;
  // pto: %c1
  const int64_t v90 = 1;
  // pto: %c32
  const int64_t v91 = 32;
  // pto: %c40
  const int64_t v92 = 40;
  // pto: %c80
  const int64_t v93 = 80;
  // pto: %c160
  const int64_t v94 = 160;
  // pto: %c2304
  const int64_t v95 = 2304;
  // pto: %c184320
  const int64_t v96 = 184320;
  // pto: %pto0
  const int64_t v97 = 1;
  // pto: %pto0
  const int64_t v98 = 1;
  // pto: %pto0
  const int64_t v99 = 1;
  // pto: %pto0
  int64_t v100 = v96 * v91;
  // pto: %pto0
  int64_t v101 = v99 * v100;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v102 = pto::Shape<1, 1, 1, -1, -1>(v97, v98, v99, v96, v91);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v103 = pto::Stride<-1, -1, -1, -1, -1>(v98 * v101, v101, v100, v91, v90);
  // pto: %pto0
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v104 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v102, v103);
  // pto: %pto1
  const int64_t v105 = 1;
  // pto: %pto1
  const int64_t v106 = 1;
  // pto: %pto1
  const int64_t v107 = 1;
  // pto: %pto1
  int64_t v108 = v95 * v94;
  // pto: %pto1
  int64_t v109 = v107 * v108;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v110 = pto::Shape<1, 1, 1, -1, -1>(v105, v106, v107, v95, v94);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v111 = pto::Stride<-1, -1, -1, -1, -1>(v106 * v109, v109, v108, v94, v90);
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v112 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v110, v111);
  // pto: %pto2
  const int64_t v113 = 1;
  // pto: %pto2
  const int64_t v114 = 1;
  // pto: %pto2
  const int64_t v115 = 1;
  // pto: %pto2
  int64_t v116 = v94 * v91;
  // pto: %pto2
  int64_t v117 = v115 * v116;
  // pto: %pto2
  pto::Shape<1, 1, 1, -1, -1> v118 = pto::Shape<1, 1, 1, -1, -1>(v113, v114, v115, v94, v91);
  // pto: %pto2
  pto::Stride<-1, -1, -1, -1, -1> v119 = pto::Stride<-1, -1, -1, -1, -1>(v114 * v117, v117, v116, v91, v90);
  // pto: %pto2
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v120 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v118, v119);
  // pto: %pto3
  const int64_t v121 = 1;
  // pto: %pto3
  const int64_t v122 = 1;
  // pto: %pto3
  const int64_t v123 = 1;
  // pto: %pto3
  int64_t v124 = v90 * v95;
  // pto: %pto3
  int64_t v125 = v123 * v124;
  // pto: %pto3
  pto::Shape<1, 1, 1, -1, -1> v126 = pto::Shape<1, 1, 1, -1, -1>(v121, v122, v123, v90, v95);
  // pto: %pto3
  pto::Stride<-1, -1, -1, -1, -1> v127 = pto::Stride<-1, -1, -1, -1, -1>(v122 * v125, v125, v124, v95, v90);
  // pto: %pto3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v128 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v126, v127);
  // pto: %pto4
  Tile<TileType::Vec, int8_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v129;
  // pto: %pto4
  uint64_t v130 = (uint64_t) v80;
  TASSIGN(v129, v130);
  // pto: %pto5
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v131;
  // pto: %pto5
  uint64_t v132 = (uint64_t) v79;
  TASSIGN(v131, v132);
  // pto: %pto6
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v133;
  // pto: %pto6
  uint64_t v134 = (uint64_t) v78;
  TASSIGN(v133, v134);
  // pto: %pto7
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v135;
  // pto: %pto7
  uint64_t v136 = (uint64_t) v77;
  TASSIGN(v135, v136);
  // pto: %pto8
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v137;
  // pto: %pto8
  uint64_t v138 = (uint64_t) v76;
  TASSIGN(v137, v138);
  // pto: %pto9
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v139;
  // pto: %pto9
  uint64_t v140 = (uint64_t) v75;
  TASSIGN(v139, v140);
  // pto: %pto10
  Tile<TileType::Vec, float, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v141;
  // pto: %pto10
  uint64_t v142 = (uint64_t) v74;
  TASSIGN(v141, v142);
  // pto: %pto11
  Tile<TileType::Vec, float, 32, 40, BLayout::RowMajor, 32, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v143;
  // pto: %pto11
  uint64_t v144 = (uint64_t) v73;
  TASSIGN(v143, v144);
  // pto: %pto12
  Tile<TileType::Vec, float, 32, 40, BLayout::RowMajor, 32, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v145;
  // pto: %pto12
  uint64_t v146 = (uint64_t) v72;
  TASSIGN(v145, v146);
  // pto: %pto13
  Tile<TileType::Vec, float, 32, 40, BLayout::RowMajor, 32, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v147;
  // pto: %pto13
  uint64_t v148 = (uint64_t) v71;
  TASSIGN(v147, v148);
  // pto: %pto14
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v149;
  // pto: %pto14
  uint64_t v150 = (uint64_t) v70;
  TASSIGN(v149, v150);
  // pto: %pto15
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v151;
  // pto: %pto15
  uint64_t v152 = (uint64_t) v69;
  TASSIGN(v151, v152);
  // pto: %pto16
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v153;
  // pto: %pto16
  uint64_t v154 = (uint64_t) v68;
  TASSIGN(v153, v154);
  // pto: %pto17
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v155;
  // pto: %pto17
  uint64_t v156 = (uint64_t) v67;
  TASSIGN(v155, v156);
  // pto: %pto18
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v157;
  // pto: %pto18
  uint64_t v158 = (uint64_t) v66;
  TASSIGN(v157, v158);
  // pto: %pto19
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v159;
  // pto: %pto19
  uint64_t v160 = (uint64_t) v65;
  TASSIGN(v159, v160);
  // pto: %pto20
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v161;
  // pto: %pto20
  uint64_t v162 = (uint64_t) v64;
  TASSIGN(v161, v162);
  // pto: %pto21
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v163;
  // pto: %pto21
  uint64_t v164 = (uint64_t) v63;
  TASSIGN(v163, v164);
  // pto: %pto22
  Tile<TileType::Vec, float, 1, 40, BLayout::RowMajor, 1, 40, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v165;
  // pto: %pto22
  uint64_t v166 = (uint64_t) v62;
  TASSIGN(v165, v166);
  // pto: %pto23
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v167;
  // pto: %pto23
  uint64_t v168 = (uint64_t) v61;
  TASSIGN(v167, v168);
  // pto: %pto24
  int64_t v169 = get_block_idx();
  // pto: %pto26
  // pto: %pto25
  int64_t v170 = get_block_num();
  // pto: %pto27
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  for (int64_t v171 = (int64_t) v169; v171 < v95; v171 += (int64_t) v170) {
    // pto: %pto28
    ;
    int64_t v172 = (int64_t) ((uint64_t) v171 * (uint64_t) v93);
    // pto: %pto30
    ;
    __gm__ int8_t* v173 = PTOAS__GLOBAL_TENSOR_DATA(v104);
    // pto: %pto30
    ;
    const int64_t v174 = 0;
    // pto: %pto30
    ;
    const int64_t v175 = 32;
    // pto: %pto30
    ;
    pto::Shape<1, 1, 1, 40, 32> v176 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto30
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v177 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto30
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v178 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v173 + (v174 + v172 * v175), v176, v177);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v129, v178);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto31
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v179;
    // pto: %pto31
    ;
    uint64_t v180 = (uint64_t) v60;
    TASSIGN(v179, v180);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RoundMode v181 = RoundMode::CAST_RINT;
    SaturationMode v182 = SaturationMode::ON;
    TCVT(v179, v129, v181, v182);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    // pto: %pto32
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v183;
    // pto: %pto32
    ;
    uint64_t v184 = (uint64_t) v59;
    TASSIGN(v183, v184);
    pipe_barrier(PIPE_V);
    RoundMode v185 = RoundMode::CAST_RINT;
    SaturationMode v186 = SaturationMode::ON;
    TCVT(v183, v179, v185, v186);
    // pto: %pto35
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v187;
    // pto: %pto35
    ;
    uint64_t v188 = (uint64_t) v58;
    TASSIGN(v187, v188);
    pipe_barrier(PIPE_V);
    TANDS(v187, v183, v89);
    // pto: %pto36
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189;
    // pto: %pto36
    ;
    uint64_t v190 = (uint64_t) v57;
    TASSIGN(v189, v190);
    TSHRS(v189, v183, v88);
    // pto: %pto37
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191;
    // pto: %pto37
    ;
    uint64_t v192 = (uint64_t) v56;
    TASSIGN(v191, v192);
    pipe_barrier(PIPE_V);
    TANDS(v191, v189, v89);
    // pto: %pto38
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193;
    // pto: %pto38
    ;
    uint64_t v194 = (uint64_t) v55;
    TASSIGN(v193, v194);
    // pto: %pto40
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v195;
    // pto: %pto40
    ;
    uint64_t v196 = (uint64_t) v54;
    TASSIGN(v195, v196);
    TANDS(v195, v187, v87);
    // pto: %pto42
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v197;
    // pto: %pto42
    ;
    uint64_t v198 = (uint64_t) v53;
    TASSIGN(v197, v198);
    TSHRS(v197, v187, v86);
    // pto: %pto44
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v199;
    // pto: %pto44
    ;
    uint64_t v200 = (uint64_t) v52;
    TASSIGN(v199, v200);
    pipe_barrier(PIPE_V);
    TADDS(v199, v195, v85);
    // pto: %pto46
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v201;
    // pto: %pto46
    ;
    uint64_t v202 = (uint64_t) v51;
    TASSIGN(v201, v202);
    pipe_barrier(PIPE_V);
    TMAXS(v201, v199, v84);
    // pto: %pto48
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v203;
    // pto: %pto48
    ;
    uint64_t v204 = (uint64_t) v50;
    TASSIGN(v203, v204);
    TADDS(v203, v195, v83);
    // pto: %pto50
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v205;
    // pto: %pto50
    ;
    uint64_t v206 = (uint64_t) v49;
    TASSIGN(v205, v206);
    pipe_barrier(PIPE_V);
    TMAXS(v205, v203, v84);
    // pto: %pto51
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v207;
    // pto: %pto51
    ;
    uint64_t v208 = (uint64_t) v48;
    TASSIGN(v207, v208);
    TADD(v207, v195, v201);
    // pto: %pto52
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v209;
    // pto: %pto52
    ;
    uint64_t v210 = (uint64_t) v47;
    TASSIGN(v209, v210);
    pipe_barrier(PIPE_V);
    TADD(v209, v207, v205);
    // pto: %pto53
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v211;
    // pto: %pto53
    ;
    uint64_t v212 = (uint64_t) v46;
    TASSIGN(v211, v212);
    pipe_barrier(PIPE_V);
    TADD(v211, v209, v205);
    // pto: %pto55
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213;
    // pto: %pto55
    ;
    uint64_t v214 = (uint64_t) v45;
    TASSIGN(v213, v214);
    TMULS(v213, v197, v82);
    // pto: %pto57
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v215;
    // pto: %pto57
    ;
    uint64_t v216 = (uint64_t) v44;
    TASSIGN(v215, v216);
    pipe_barrier(PIPE_V);
    TADDS(v215, v213, v81);
    pipe_barrier(PIPE_V);
    TMUL(v193, v211, v215);
    // pto: %pto58
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v217;
    // pto: %pto58
    ;
    uint64_t v218 = (uint64_t) v43;
    TASSIGN(v217, v218);
    // pto: %pto60
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v219;
    // pto: %pto60
    ;
    uint64_t v220 = (uint64_t) v42;
    TASSIGN(v219, v220);
    TANDS(v219, v191, v87);
    // pto: %pto62
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v221;
    // pto: %pto62
    ;
    uint64_t v222 = (uint64_t) v41;
    TASSIGN(v221, v222);
    TSHRS(v221, v191, v86);
    // pto: %pto64
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v223;
    // pto: %pto64
    ;
    uint64_t v224 = (uint64_t) v40;
    TASSIGN(v223, v224);
    pipe_barrier(PIPE_V);
    TADDS(v223, v219, v85);
    // pto: %pto66
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225;
    // pto: %pto66
    ;
    uint64_t v226 = (uint64_t) v39;
    TASSIGN(v225, v226);
    pipe_barrier(PIPE_V);
    TMAXS(v225, v223, v84);
    // pto: %pto68
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227;
    // pto: %pto68
    ;
    uint64_t v228 = (uint64_t) v38;
    TASSIGN(v227, v228);
    TADDS(v227, v219, v83);
    // pto: %pto70
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229;
    // pto: %pto70
    ;
    uint64_t v230 = (uint64_t) v37;
    TASSIGN(v229, v230);
    pipe_barrier(PIPE_V);
    TMAXS(v229, v227, v84);
    // pto: %pto71
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v231;
    // pto: %pto71
    ;
    uint64_t v232 = (uint64_t) v36;
    TASSIGN(v231, v232);
    TADD(v231, v219, v225);
    // pto: %pto72
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233;
    // pto: %pto72
    ;
    uint64_t v234 = (uint64_t) v35;
    TASSIGN(v233, v234);
    pipe_barrier(PIPE_V);
    TADD(v233, v231, v229);
    // pto: %pto73
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235;
    // pto: %pto73
    ;
    uint64_t v236 = (uint64_t) v34;
    TASSIGN(v235, v236);
    pipe_barrier(PIPE_V);
    TADD(v235, v233, v229);
    // pto: %pto75
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237;
    // pto: %pto75
    ;
    uint64_t v238 = (uint64_t) v33;
    TASSIGN(v237, v238);
    TMULS(v237, v221, v82);
    // pto: %pto77
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239;
    // pto: %pto77
    ;
    uint64_t v240 = (uint64_t) v32;
    TASSIGN(v239, v240);
    pipe_barrier(PIPE_V);
    TADDS(v239, v237, v81);
    pipe_barrier(PIPE_V);
    TMUL(v217, v235, v239);
    // pto: %pto78
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241;
    // pto: %pto78
    ;
    uint64_t v242 = (uint64_t) v31;
    TASSIGN(v241, v242);
    RoundMode v243 = RoundMode::CAST_RINT;
    SaturationMode v244 = SaturationMode::ON;
    TCVT(v241, v193, v243, v244);
    pipe_barrier(PIPE_V);
    RoundMode v245 = RoundMode::CAST_RINT;
    SaturationMode v246 = SaturationMode::ON;
    TCVT(v131, v241, v245, v246);
    // pto: %pto79
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247;
    // pto: %pto79
    ;
    uint64_t v248 = (uint64_t) v30;
    TASSIGN(v247, v248);
    RoundMode v249 = RoundMode::CAST_RINT;
    SaturationMode v250 = SaturationMode::ON;
    TCVT(v247, v217, v249, v250);
    pipe_barrier(PIPE_V);
    RoundMode v251 = RoundMode::CAST_RINT;
    SaturationMode v252 = SaturationMode::ON;
    TCVT(v133, v247, v251, v252);
    // pto: %pto80
    ;
    __gm__ float* v253 = PTOAS__GLOBAL_TENSOR_DATA(v120);
    // pto: %pto80
    ;
    pto::Shape<1, 1, 1, 40, 32> v254 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto80
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v255 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto80
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v256 = GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v253, v254, v255);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    TLOAD(v135, v256);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %pto81
    ;
    __gm__ float* v257 = PTOAS__GLOBAL_TENSOR_DATA(v120);
    // pto: %pto81
    ;
    unsigned v258 = 2560;
    // pto: %pto81
    ;
    pto::Shape<1, 1, 1, 40, 32> v259 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto81
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v260 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto81
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v261 = GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v257 + v258, v259, v260);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    TLOAD(v137, v261);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMUL(v139, v131, v135);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);
    TMUL(v141, v133, v137);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    TTRANS(v143, v139, v147);
    pipe_barrier(PIPE_V);
    TCOLSUM(v149, v143);
    TTRANS(v145, v141, v147);
    pipe_barrier(PIPE_V);
    TCOLSUM(v151, v145);
    // pto: %pto82
    ;
    __gm__ float* v262 = PTOAS__GLOBAL_TENSOR_DATA(v112);
    // pto: %pto82
    ;
    const int64_t v263 = 0;
    // pto: %pto82
    ;
    const int64_t v264 = 160;
    // pto: %pto82
    ;
    pto::Shape<1, 1, 1, 1, 40> v265 = pto::Shape<1, 1, 1, 1, 40>();
    // pto: %pto82
    ;
    pto::Stride<160, 160, 160, 160, 1> v266 = pto::Stride<160, 160, 160, 160, 1>();
    // pto: %pto82
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND> v267 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND>(v262 + (v263 + v171 * v264), v265, v266);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    TLOAD(v153, v267);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    // pto: %pto83
    ;
    __gm__ float* v268 = PTOAS__GLOBAL_TENSOR_DATA(v112);
    // pto: %pto83
    ;
    const int64_t v269 = 80;
    // pto: %pto83
    ;
    const int64_t v270 = 160;
    // pto: %pto83
    ;
    pto::Shape<1, 1, 1, 1, 40> v271 = pto::Shape<1, 1, 1, 1, 40>();
    // pto: %pto83
    ;
    pto::Stride<160, 160, 160, 160, 1> v272 = pto::Stride<160, 160, 160, 160, 1>();
    // pto: %pto83
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND> v273 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND>(v268 + (v269 + v171 * v270), v271, v272);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    TLOAD(v155, v273);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);
    TMUL(v157, v149, v153);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    TMUL(v159, v151, v155);
    pipe_barrier(PIPE_V);
    TADD(v161, v157, v159);
    pipe_barrier(PIPE_V);
    TMOV(v163, v161);
    // pto: %pto85
    ;
    __gm__ int8_t* v274 = PTOAS__GLOBAL_TENSOR_DATA(v104);
    // pto: %pto85
    ;
    const int64_t v275 = 0;
    // pto: %pto85
    ;
    const int64_t v276 = 32;
    // pto: %pto85
    ;
    pto::Shape<1, 1, 1, 40, 32> v277 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto85
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v278 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto84, %pto85
    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v279 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v274 + (v275 + (int64_t) ((uint64_t) v172 + (uint64_t) v92) * v276), v277, v278);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    TLOAD(v129, v279);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    // pto: %pto86
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v280;
    // pto: %pto86
    ;
    uint64_t v281 = (uint64_t) v29;
    TASSIGN(v280, v281);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    RoundMode v282 = RoundMode::CAST_RINT;
    SaturationMode v283 = SaturationMode::ON;
    TCVT(v280, v129, v282, v283);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    // pto: %pto87
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v284;
    // pto: %pto87
    ;
    uint64_t v285 = (uint64_t) v28;
    TASSIGN(v284, v285);
    pipe_barrier(PIPE_V);
    RoundMode v286 = RoundMode::CAST_RINT;
    SaturationMode v287 = SaturationMode::ON;
    TCVT(v284, v280, v286, v287);
    // pto: %pto90
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v288;
    // pto: %pto90
    ;
    uint64_t v289 = (uint64_t) v27;
    TASSIGN(v288, v289);
    pipe_barrier(PIPE_V);
    TANDS(v288, v284, v89);
    // pto: %pto91
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v290;
    // pto: %pto91
    ;
    uint64_t v291 = (uint64_t) v26;
    TASSIGN(v290, v291);
    TSHRS(v290, v284, v88);
    // pto: %pto92
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v292;
    // pto: %pto92
    ;
    uint64_t v293 = (uint64_t) v25;
    TASSIGN(v292, v293);
    pipe_barrier(PIPE_V);
    TANDS(v292, v290, v89);
    // pto: %pto93
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v294;
    // pto: %pto93
    ;
    uint64_t v295 = (uint64_t) v24;
    TASSIGN(v294, v295);
    // pto: %pto95
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296;
    // pto: %pto95
    ;
    uint64_t v297 = (uint64_t) v23;
    TASSIGN(v296, v297);
    TANDS(v296, v288, v87);
    // pto: %pto97
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v298;
    // pto: %pto97
    ;
    uint64_t v299 = (uint64_t) v22;
    TASSIGN(v298, v299);
    TSHRS(v298, v288, v86);
    // pto: %pto99
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v300;
    // pto: %pto99
    ;
    uint64_t v301 = (uint64_t) v21;
    TASSIGN(v300, v301);
    pipe_barrier(PIPE_V);
    TADDS(v300, v296, v85);
    // pto: %pto101
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v302;
    // pto: %pto101
    ;
    uint64_t v303 = (uint64_t) v20;
    TASSIGN(v302, v303);
    pipe_barrier(PIPE_V);
    TMAXS(v302, v300, v84);
    // pto: %pto103
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v304;
    // pto: %pto103
    ;
    uint64_t v305 = (uint64_t) v19;
    TASSIGN(v304, v305);
    TADDS(v304, v296, v83);
    // pto: %pto105
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v306;
    // pto: %pto105
    ;
    uint64_t v307 = (uint64_t) v18;
    TASSIGN(v306, v307);
    pipe_barrier(PIPE_V);
    TMAXS(v306, v304, v84);
    // pto: %pto106
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v308;
    // pto: %pto106
    ;
    uint64_t v309 = (uint64_t) v17;
    TASSIGN(v308, v309);
    TADD(v308, v296, v302);
    // pto: %pto107
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v310;
    // pto: %pto107
    ;
    uint64_t v311 = (uint64_t) v16;
    TASSIGN(v310, v311);
    pipe_barrier(PIPE_V);
    TADD(v310, v308, v306);
    // pto: %pto108
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v312;
    // pto: %pto108
    ;
    uint64_t v313 = (uint64_t) v15;
    TASSIGN(v312, v313);
    pipe_barrier(PIPE_V);
    TADD(v312, v310, v306);
    // pto: %pto110
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v314;
    // pto: %pto110
    ;
    uint64_t v315 = (uint64_t) v14;
    TASSIGN(v314, v315);
    TMULS(v314, v298, v82);
    // pto: %pto112
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v316;
    // pto: %pto112
    ;
    uint64_t v317 = (uint64_t) v13;
    TASSIGN(v316, v317);
    pipe_barrier(PIPE_V);
    TADDS(v316, v314, v81);
    pipe_barrier(PIPE_V);
    TMUL(v294, v312, v316);
    // pto: %pto113
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v318;
    // pto: %pto113
    ;
    uint64_t v319 = (uint64_t) v57;
    TASSIGN(v318, v319);
    // pto: %pto115
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v320;
    // pto: %pto115
    ;
    uint64_t v321 = (uint64_t) v12;
    TASSIGN(v320, v321);
    TANDS(v320, v292, v87);
    // pto: %pto117
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v322;
    // pto: %pto117
    ;
    uint64_t v323 = (uint64_t) v11;
    TASSIGN(v322, v323);
    TSHRS(v322, v292, v86);
    // pto: %pto119
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v324;
    // pto: %pto119
    ;
    uint64_t v325 = (uint64_t) v10;
    TASSIGN(v324, v325);
    pipe_barrier(PIPE_V);
    TADDS(v324, v320, v85);
    // pto: %pto121
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v326;
    // pto: %pto121
    ;
    uint64_t v327 = (uint64_t) v9;
    TASSIGN(v326, v327);
    pipe_barrier(PIPE_V);
    TMAXS(v326, v324, v84);
    // pto: %pto123
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v328;
    // pto: %pto123
    ;
    uint64_t v329 = (uint64_t) v8;
    TASSIGN(v328, v329);
    TADDS(v328, v320, v83);
    // pto: %pto125
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v330;
    // pto: %pto125
    ;
    uint64_t v331 = (uint64_t) v7;
    TASSIGN(v330, v331);
    pipe_barrier(PIPE_V);
    TMAXS(v330, v328, v84);
    // pto: %pto126
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v332;
    // pto: %pto126
    ;
    uint64_t v333 = (uint64_t) v6;
    TASSIGN(v332, v333);
    TADD(v332, v320, v326);
    // pto: %pto127
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v334;
    // pto: %pto127
    ;
    uint64_t v335 = (uint64_t) v5;
    TASSIGN(v334, v335);
    pipe_barrier(PIPE_V);
    TADD(v334, v332, v330);
    // pto: %pto128
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v336;
    // pto: %pto128
    ;
    uint64_t v337 = (uint64_t) v60;
    TASSIGN(v336, v337);
    pipe_barrier(PIPE_V);
    TADD(v336, v334, v330);
    // pto: %pto130
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v338;
    // pto: %pto130
    ;
    uint64_t v339 = (uint64_t) v59;
    TASSIGN(v338, v339);
    TMULS(v338, v322, v82);
    // pto: %pto132
    ;
    Tile<TileType::Vec, int16_t, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v340;
    // pto: %pto132
    ;
    uint64_t v341 = (uint64_t) v58;
    TASSIGN(v340, v341);
    pipe_barrier(PIPE_V);
    TADDS(v340, v338, v81);
    pipe_barrier(PIPE_V);
    TMUL(v318, v336, v340);
    // pto: %pto133
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v342;
    // pto: %pto133
    ;
    uint64_t v343 = (uint64_t) v56;
    TASSIGN(v342, v343);
    RoundMode v344 = RoundMode::CAST_RINT;
    SaturationMode v345 = SaturationMode::ON;
    TCVT(v342, v294, v344, v345);
    pipe_barrier(PIPE_V);
    RoundMode v346 = RoundMode::CAST_RINT;
    SaturationMode v347 = SaturationMode::ON;
    TCVT(v131, v342, v346, v347);
    // pto: %pto134
    ;
    Tile<TileType::Vec, half, 40, 32, BLayout::RowMajor, 40, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v348;
    // pto: %pto134
    ;
    uint64_t v349 = (uint64_t) v54;
    TASSIGN(v348, v349);
    RoundMode v350 = RoundMode::CAST_RINT;
    SaturationMode v351 = SaturationMode::ON;
    TCVT(v348, v318, v350, v351);
    pipe_barrier(PIPE_V);
    RoundMode v352 = RoundMode::CAST_RINT;
    SaturationMode v353 = SaturationMode::ON;
    TCVT(v133, v348, v352, v353);
    // pto: %pto135
    ;
    __gm__ float* v354 = PTOAS__GLOBAL_TENSOR_DATA(v120);
    // pto: %pto135
    ;
    unsigned v355 = 1280;
    // pto: %pto135
    ;
    pto::Shape<1, 1, 1, 40, 32> v356 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto135
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v357 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto135
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v358 = GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v354 + v355, v356, v357);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    TLOAD(v135, v358);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    // pto: %pto136
    ;
    __gm__ float* v359 = PTOAS__GLOBAL_TENSOR_DATA(v120);
    // pto: %pto136
    ;
    unsigned v360 = 3840;
    // pto: %pto136
    ;
    pto::Shape<1, 1, 1, 40, 32> v361 = pto::Shape<1, 1, 1, 40, 32>();
    // pto: %pto136
    ;
    pto::Stride<1280, 1280, 1280, 32, 1> v362 = pto::Stride<1280, 1280, 1280, 32, 1>();
    // pto: %pto136
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND> v363 = GlobalTensor<float, pto::Shape<1, 1, 1, 40, 32>, pto::Stride<1280, 1280, 1280, 32, 1>, pto::Layout::ND>(v359 + v360, v361, v362);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    TLOAD(v137, v363);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    TMUL(v139, v131, v135);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    pipe_barrier(PIPE_V);
    TMUL(v141, v133, v137);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    TTRANS(v143, v139, v147);
    pipe_barrier(PIPE_V);
    TCOLSUM(v149, v143);
    TTRANS(v145, v141, v147);
    pipe_barrier(PIPE_V);
    TCOLSUM(v151, v145);
    // pto: %pto137
    ;
    __gm__ float* v364 = PTOAS__GLOBAL_TENSOR_DATA(v112);
    // pto: %pto137
    ;
    const int64_t v365 = 40;
    // pto: %pto137
    ;
    const int64_t v366 = 160;
    // pto: %pto137
    ;
    pto::Shape<1, 1, 1, 1, 40> v367 = pto::Shape<1, 1, 1, 1, 40>();
    // pto: %pto137
    ;
    pto::Stride<160, 160, 160, 160, 1> v368 = pto::Stride<160, 160, 160, 160, 1>();
    // pto: %pto137
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND> v369 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND>(v364 + (v365 + v171 * v366), v367, v368);
    pipe_barrier(PIPE_ALL);
    TLOAD(v153, v369);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %pto138
    ;
    __gm__ float* v370 = PTOAS__GLOBAL_TENSOR_DATA(v112);
    // pto: %pto138
    ;
    const int64_t v371 = 120;
    // pto: %pto138
    ;
    const int64_t v372 = 160;
    // pto: %pto138
    ;
    pto::Shape<1, 1, 1, 1, 40> v373 = pto::Shape<1, 1, 1, 1, 40>();
    // pto: %pto138
    ;
    pto::Stride<160, 160, 160, 160, 1> v374 = pto::Stride<160, 160, 160, 160, 1>();
    // pto: %pto138
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND> v375 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 40>, pto::Stride<160, 160, 160, 160, 1>, pto::Layout::ND>(v370 + (v371 + v171 * v372), v373, v374);
    pipe_barrier(PIPE_ALL);
    TLOAD(v155, v375);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    TMUL(v157, v149, v153);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMUL(v159, v151, v155);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    pipe_barrier(PIPE_V);
    TADD(v161, v157, v159);
    pipe_barrier(PIPE_V);
    TADD(v163, v163, v161);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    TROWSUM(v167, v163, v165);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %pto139
    ;
    __gm__ float* v376 = PTOAS__GLOBAL_TENSOR_DATA(v128);
    // pto: %pto139
    ;
    const int64_t v377 = 0;
    // pto: %pto139
    ;
    pto::Shape<1, 1, 1, 1, 1> v378 = pto::Shape<1, 1, 1, 1, 1>();
    // pto: %pto139
    ;
    pto::Stride<2304, 2304, 2304, 2304, 1> v379 = pto::Stride<2304, 2304, 2304, 2304, 1>();
    // pto: %pto139
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND> v380 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<2304, 2304, 2304, 2304, 1>, pto::Layout::ND>(v376 + (v377 + v171), v378, v379);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v380, v167);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}