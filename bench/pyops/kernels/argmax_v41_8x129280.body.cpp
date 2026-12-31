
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

static __aicore__ void bm_argmax_8_129280(__gm__ float* v1, __gm__ int32_t* v2) {
  using T = float;
  const int64_t v3 = 145920;
  const int64_t v4 = 145664;
  const int64_t v5 = 145408;
  const int64_t v6 = 145152;
  const int64_t v7 = 144896;
  const int64_t v8 = 144640;
  const int64_t v9 = 144384;
  const int64_t v10 = 144128;
  const int64_t v11 = 143872;
  const int64_t v12 = 143616;
  const int64_t v13 = 143360;
  const int64_t v14 = 143104;
  const int64_t v15 = 142848;
  const int64_t v16 = 142592;
  const int64_t v17 = 142336;
  const int64_t v18 = 142080;
  const int64_t v19 = 141824;
  const int64_t v20 = 141568;
  const int64_t v21 = 141312;
  const int64_t v22 = 141056;
  const int64_t v23 = 146176;
  const int64_t v24 = 140544;
  const int64_t v25 = 140288;
  const int64_t v26 = 140032;
  const int64_t v27 = 139776;
  const int64_t v28 = 139520;
  const int64_t v29 = 139264;
  const int64_t v30 = 139008;
  const int64_t v31 = 138752;
  const int64_t v32 = 138496;
  const int64_t v33 = 138240;
  const int64_t v34 = 137984;
  const int64_t v35 = 137728;
  const int64_t v36 = 137472;
  const int64_t v37 = 137216;
  const int64_t v38 = 136960;
  const int64_t v39 = 136704;
  const int64_t v40 = 136448;
  const int64_t v41 = 136192;
  const int64_t v42 = 135936;
  const int64_t v43 = 135680;
  const int64_t v44 = 140800;
  const int64_t v45 = 135168;
  const int64_t v46 = 134912;
  const int64_t v47 = 134656;
  const int64_t v48 = 134400;
  const int64_t v49 = 134144;
  const int64_t v50 = 133888;
  const int64_t v51 = 133632;
  const int64_t v52 = 133376;
  const int64_t v53 = 133120;
  const int64_t v54 = 132864;
  const int64_t v55 = 132608;
  const int64_t v56 = 132352;
  const int64_t v57 = 132096;
  const int64_t v58 = 131840;
  const int64_t v59 = 131584;
  const int64_t v60 = 131328;
  const int64_t v61 = 131072;
  const int64_t v62 = 130816;
  const int64_t v63 = 130560;
  const int64_t v64 = 130304;
  const int64_t v65 = 135424;
  const int64_t v66 = 129792;
  const int64_t v67 = 129536;
  const int64_t v68 = 129280;
  const int64_t v69 = 129024;
  const int64_t v70 = 128768;
  const int64_t v71 = 128512;
  const int64_t v72 = 128256;
  const int64_t v73 = 128000;
  const int64_t v74 = 127744;
  const int64_t v75 = 127488;
  const int64_t v76 = 127232;
  const int64_t v77 = 126976;
  const int64_t v78 = 126720;
  const int64_t v79 = 126464;
  const int64_t v80 = 126208;
  const int64_t v81 = 125952;
  const int64_t v82 = 125696;
  const int64_t v83 = 125440;
  const int64_t v84 = 125184;
  const int64_t v85 = 124928;
  const int64_t v86 = 130048;
  const int64_t v87 = 124416;
  const int64_t v88 = 124160;
  const int64_t v89 = 123904;
  const int64_t v90 = 123648;
  const int64_t v91 = 123392;
  const int64_t v92 = 123136;
  const int64_t v93 = 122880;
  const int64_t v94 = 122624;
  const int64_t v95 = 122368;
  const int64_t v96 = 122112;
  const int64_t v97 = 121856;
  const int64_t v98 = 121600;
  const int64_t v99 = 121344;
  const int64_t v100 = 121088;
  const int64_t v101 = 120832;
  const int64_t v102 = 120576;
  const int64_t v103 = 120320;
  const int64_t v104 = 120064;
  const int64_t v105 = 119808;
  const int64_t v106 = 119552;
  const int64_t v107 = 124672;
  const int64_t v108 = 119040;
  const int64_t v109 = 118784;
  const int64_t v110 = 118528;
  const int64_t v111 = 118272;
  const int64_t v112 = 118016;
  const int64_t v113 = 117760;
  const int64_t v114 = 117504;
  const int64_t v115 = 117248;
  const int64_t v116 = 116992;
  const int64_t v117 = 116736;
  const int64_t v118 = 116480;
  const int64_t v119 = 116224;
  const int64_t v120 = 115968;
  const int64_t v121 = 115712;
  const int64_t v122 = 115456;
  const int64_t v123 = 115200;
  const int64_t v124 = 114944;
  const int64_t v125 = 114688;
  const int64_t v126 = 114432;
  const int64_t v127 = 114176;
  const int64_t v128 = 119296;
  const int64_t v129 = 113664;
  const int64_t v130 = 113408;
  const int64_t v131 = 113152;
  const int64_t v132 = 112896;
  const int64_t v133 = 112640;
  const int64_t v134 = 112384;
  const int64_t v135 = 112128;
  const int64_t v136 = 111872;
  const int64_t v137 = 111616;
  const int64_t v138 = 111360;
  const int64_t v139 = 111104;
  const int64_t v140 = 110848;
  const int64_t v141 = 110592;
  const int64_t v142 = 110336;
  const int64_t v143 = 110080;
  const int64_t v144 = 109824;
  const int64_t v145 = 109568;
  const int64_t v146 = 109312;
  const int64_t v147 = 109056;
  const int64_t v148 = 108800;
  const int64_t v149 = 113920;
  const int64_t v150 = 108288;
  const int64_t v151 = 108032;
  const int64_t v152 = 107776;
  const int64_t v153 = 107520;
  const int64_t v154 = 107264;
  const int64_t v155 = 107008;
  const int64_t v156 = 106752;
  const int64_t v157 = 106496;
  const int64_t v158 = 106240;
  const int64_t v159 = 105984;
  const int64_t v160 = 105728;
  const int64_t v161 = 105472;
  const int64_t v162 = 105216;
  const int64_t v163 = 104960;
  const int64_t v164 = 104704;
  const int64_t v165 = 104448;
  const int64_t v166 = 104192;
  const int64_t v167 = 103936;
  const int64_t v168 = 103680;
  const int64_t v169 = 103424;
  const int64_t v170 = 108544;
  const int64_t v171 = 51712;
  const int64_t v172 = 0;
  const int32_t v173 = 116352;
  const int32_t v174 = 103424;
  const int32_t v175 = 90496;
  const int32_t v176 = 77568;
  const int32_t v177 = 64640;
  const int32_t v178 = 51712;
  const int32_t v179 = 38784;
  const int32_t v180 = 25856;
  const int32_t v181 = 12928;
  const int32_t v182 = 0;
  const float v183 = -3.39999995E+38f;
  const int64_t v184 = 0;
  // pto: %c1
  const int64_t v185 = 1;
  // pto: %c8
  const int64_t v186 = 8;
  // pto: %c129280
  const int64_t v187 = 129280;
  // pto: %pto0
  const int64_t v188 = 1;
  // pto: %pto0
  const int64_t v189 = 1;
  // pto: %pto0
  const int64_t v190 = 1;
  // pto: %pto0
  int64_t v191 = v186 * v187;
  // pto: %pto0
  int64_t v192 = v190 * v191;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v193 = pto::Shape<1, 1, 1, -1, -1>(v188, v189, v190, v186, v187);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v194 = pto::Stride<-1, -1, -1, -1, -1>(v189 * v192, v192, v191, v187, v185);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v195 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v193, v194);
  // pto: %pto1
  const int64_t v196 = 1;
  // pto: %pto1
  const int64_t v197 = 1;
  // pto: %pto1
  const int64_t v198 = 1;
  // pto: %pto1
  int64_t v199 = v186 * v185;
  // pto: %pto1
  int64_t v200 = v198 * v199;
  // pto: %pto1
  pto::Shape<1, 1, 1, -1, -1> v201 = pto::Shape<1, 1, 1, -1, -1>(v196, v197, v198, v186, v185);
  // pto: %pto1
  pto::Stride<-1, -1, -1, -1, -1> v202 = pto::Stride<-1, -1, -1, -1, -1>(v197 * v200, v200, v199, v185, v185);
  // pto: %pto1
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v203 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v201, v202);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 12928, BLayout::RowMajor, 1, 12928, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204;
  // pto: %pto2
  uint64_t v205 = (uint64_t) v171;
  TASSIGN(v204, v205);
  // pto: %pto3
  Tile<TileType::Vec, float, 1, 12928, BLayout::RowMajor, 1, 12928, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v206;
  // pto: %pto3
  uint64_t v207 = (uint64_t) v172;
  TASSIGN(v206, v207);
  // pto: %pto4
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208;
  // pto: %pto4
  uint64_t v209 = (uint64_t) v170;
  TASSIGN(v208, v209);
  // pto: %pto5
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v210;
  // pto: %pto5
  uint64_t v211 = (uint64_t) v169;
  TASSIGN(v210, v211);
  // pto: %pto6
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v212;
  // pto: %pto6
  uint64_t v213 = (uint64_t) v168;
  TASSIGN(v212, v213);
  // pto: %pto7
  __gm__ float* v214 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto7
  pto::Shape<1, 1, 1, 1, 12928> v215 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto7
  pto::Stride<129280, 129280, 129280, 129280, 1> v216 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v217 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v214, v215, v216);
  TLOAD(v204, v217);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v210, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v212, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto8
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v218;
  // pto: %pto8
  uint64_t v219 = (uint64_t) v167;
  TASSIGN(v218, v219);
  // pto: %pto9
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v220;
  // pto: %pto9
  uint64_t v221 = (uint64_t) v166;
  TASSIGN(v220, v221);
  // pto: %pto10
  __gm__ float* v222 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto10
  unsigned v223 = 12928;
  // pto: %pto10
  pto::Shape<1, 1, 1, 1, 12928> v224 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto10
  pto::Stride<129280, 129280, 129280, 129280, 1> v225 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v226 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v222 + v223, v224, v225);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v226);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TROWARGMAX(v218, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v220, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto11
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227;
  // pto: %pto11
  uint64_t v228 = (uint64_t) v165;
  TASSIGN(v227, v228);
  // pto: %pto12
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229;
  // pto: %pto12
  uint64_t v230 = (uint64_t) v164;
  TASSIGN(v229, v230);
  // pto: %pto13
  __gm__ float* v231 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto13
  unsigned v232 = 25856;
  // pto: %pto13
  pto::Shape<1, 1, 1, 1, 12928> v233 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto13
  pto::Stride<129280, 129280, 129280, 129280, 1> v234 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto13
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v235 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v231 + v232, v233, v234);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v204, v235);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TROWARGMAX(v227, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v229, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto14
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v236;
  // pto: %pto14
  uint64_t v237 = (uint64_t) v163;
  TASSIGN(v236, v237);
  // pto: %pto15
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v238;
  // pto: %pto15
  uint64_t v239 = (uint64_t) v162;
  TASSIGN(v238, v239);
  // pto: %pto16
  __gm__ float* v240 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto16
  unsigned v241 = 38784;
  // pto: %pto16
  pto::Shape<1, 1, 1, 1, 12928> v242 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto16
  pto::Stride<129280, 129280, 129280, 129280, 1> v243 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto16
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v244 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v240 + v241, v242, v243);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v204, v244);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TROWARGMAX(v236, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v238, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto17
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245;
  // pto: %pto17
  uint64_t v246 = (uint64_t) v161;
  TASSIGN(v245, v246);
  // pto: %pto18
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247;
  // pto: %pto18
  uint64_t v248 = (uint64_t) v160;
  TASSIGN(v247, v248);
  // pto: %pto19
  __gm__ float* v249 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto19
  unsigned v250 = 51712;
  // pto: %pto19
  pto::Shape<1, 1, 1, 1, 12928> v251 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto19
  pto::Stride<129280, 129280, 129280, 129280, 1> v252 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v253 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v249 + v250, v251, v252);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v204, v253);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TROWARGMAX(v245, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v247, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto20
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v254;
  // pto: %pto20
  uint64_t v255 = (uint64_t) v159;
  TASSIGN(v254, v255);
  // pto: %pto21
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v256;
  // pto: %pto21
  uint64_t v257 = (uint64_t) v158;
  TASSIGN(v256, v257);
  // pto: %pto22
  __gm__ float* v258 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto22
  unsigned v259 = 64640;
  // pto: %pto22
  pto::Shape<1, 1, 1, 1, 12928> v260 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto22
  pto::Stride<129280, 129280, 129280, 129280, 1> v261 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto22
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v262 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v258 + v259, v260, v261);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v204, v262);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TROWARGMAX(v254, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v256, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto23
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v263;
  // pto: %pto23
  uint64_t v264 = (uint64_t) v157;
  TASSIGN(v263, v264);
  // pto: %pto24
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265;
  // pto: %pto24
  uint64_t v266 = (uint64_t) v156;
  TASSIGN(v265, v266);
  // pto: %pto25
  __gm__ float* v267 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto25
  unsigned v268 = 77568;
  // pto: %pto25
  pto::Shape<1, 1, 1, 1, 12928> v269 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto25
  pto::Stride<129280, 129280, 129280, 129280, 1> v270 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto25
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v271 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v267 + v268, v269, v270);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  TLOAD(v204, v271);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TROWARGMAX(v263, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v265, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto26
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v272;
  // pto: %pto26
  uint64_t v273 = (uint64_t) v155;
  TASSIGN(v272, v273);
  // pto: %pto27
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v274;
  // pto: %pto27
  uint64_t v275 = (uint64_t) v154;
  TASSIGN(v274, v275);
  // pto: %pto28
  __gm__ float* v276 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto28
  unsigned v277 = 90496;
  // pto: %pto28
  pto::Shape<1, 1, 1, 1, 12928> v278 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto28
  pto::Stride<129280, 129280, 129280, 129280, 1> v279 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto28
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v280 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v276 + v277, v278, v279);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
  TLOAD(v204, v280);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  TROWARGMAX(v272, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v274, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  // pto: %pto29
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v281;
  // pto: %pto29
  uint64_t v282 = (uint64_t) v153;
  TASSIGN(v281, v282);
  // pto: %pto30
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v283;
  // pto: %pto30
  uint64_t v284 = (uint64_t) v152;
  TASSIGN(v283, v284);
  // pto: %pto31
  __gm__ float* v285 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto31
  unsigned v286 = 103424;
  // pto: %pto31
  pto::Shape<1, 1, 1, 1, 12928> v287 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto31
  pto::Stride<129280, 129280, 129280, 129280, 1> v288 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto31
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v289 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v285 + v286, v287, v288);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
  TLOAD(v204, v289);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v281, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v283, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto32
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v290;
  // pto: %pto32
  uint64_t v291 = (uint64_t) v151;
  TASSIGN(v290, v291);
  // pto: %pto33
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v292;
  // pto: %pto33
  uint64_t v293 = (uint64_t) v150;
  TASSIGN(v292, v293);
  // pto: %pto34
  __gm__ float* v294 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto34
  unsigned v295 = 116352;
  // pto: %pto34
  pto::Shape<1, 1, 1, 1, 12928> v296 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto34
  pto::Stride<129280, 129280, 129280, 129280, 1> v297 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto34
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v298 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v294 + v295, v296, v297);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v298);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v290, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v292, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto38
  float v299 = v212.GetValue(v184);
  // pto: %pto39
  int32_t v300 = v210.GetValue(v184);
  // pto: %pto40
  bool v301 = v299 != v299 || v183 != v183;
  // pto: %pto40
  bool v302 = (v299 == v299 && v183 == v183) && v299 > v183;
  // pto: %pto43
  float v303 = v302 ? v299 : v183;
  // pto: %pto44
  int32_t v304 = v302 ? v300 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto45
  float v305 = v220.GetValue(v184);
  // pto: %pto46
  int32_t v306 = v218.GetValue(v184);
  // pto: %pto47
  bool v307 = v305 != v305 || v303 != v303;
  // pto: %pto47
  bool v308 = (v305 == v305 && v303 == v303) && v305 > v303;
  // pto: %pto50
  float v309 = v308 ? v305 : v303;
  // pto: %pto49, %pto51
  int32_t v310 = v308 ? (int32_t) ((uint32_t) v306 + (uint32_t) v181) : v304;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto52
  float v311 = v229.GetValue(v184);
  // pto: %pto53
  int32_t v312 = v227.GetValue(v184);
  // pto: %pto54
  bool v313 = v311 != v311 || v309 != v309;
  // pto: %pto54
  bool v314 = (v311 == v311 && v309 == v309) && v311 > v309;
  // pto: %pto57
  float v315 = v314 ? v311 : v309;
  // pto: %pto56, %pto58
  int32_t v316 = v314 ? (int32_t) ((uint32_t) v312 + (uint32_t) v180) : v310;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto59
  float v317 = v238.GetValue(v184);
  // pto: %pto60
  int32_t v318 = v236.GetValue(v184);
  // pto: %pto61
  bool v319 = v317 != v317 || v315 != v315;
  // pto: %pto61
  bool v320 = (v317 == v317 && v315 == v315) && v317 > v315;
  // pto: %pto64
  float v321 = v320 ? v317 : v315;
  // pto: %pto63, %pto65
  int32_t v322 = v320 ? (int32_t) ((uint32_t) v318 + (uint32_t) v179) : v316;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto66
  float v323 = v247.GetValue(v184);
  // pto: %pto67
  int32_t v324 = v245.GetValue(v184);
  // pto: %pto68
  bool v325 = v323 != v323 || v321 != v321;
  // pto: %pto68
  bool v326 = (v323 == v323 && v321 == v321) && v323 > v321;
  // pto: %pto71
  float v327 = v326 ? v323 : v321;
  // pto: %pto70, %pto72
  int32_t v328 = v326 ? (int32_t) ((uint32_t) v324 + (uint32_t) v178) : v322;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto73
  float v329 = v256.GetValue(v184);
  // pto: %pto74
  int32_t v330 = v254.GetValue(v184);
  // pto: %pto75
  bool v331 = v329 != v329 || v327 != v327;
  // pto: %pto75
  bool v332 = (v329 == v329 && v327 == v327) && v329 > v327;
  // pto: %pto78
  float v333 = v332 ? v329 : v327;
  // pto: %pto77, %pto79
  int32_t v334 = v332 ? (int32_t) ((uint32_t) v330 + (uint32_t) v177) : v328;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto80
  float v335 = v265.GetValue(v184);
  // pto: %pto81
  int32_t v336 = v263.GetValue(v184);
  // pto: %pto82
  bool v337 = v335 != v335 || v333 != v333;
  // pto: %pto82
  bool v338 = (v335 == v335 && v333 == v333) && v335 > v333;
  // pto: %pto85
  float v339 = v338 ? v335 : v333;
  // pto: %pto84, %pto86
  int32_t v340 = v338 ? (int32_t) ((uint32_t) v336 + (uint32_t) v176) : v334;
  pipe_barrier(PIPE_ALL);
  // pto: %pto87
  float v341 = v274.GetValue(v184);
  // pto: %pto88
  int32_t v342 = v272.GetValue(v184);
  // pto: %pto89
  bool v343 = v341 != v341 || v339 != v339;
  // pto: %pto89
  bool v344 = (v341 == v341 && v339 == v339) && v341 > v339;
  // pto: %pto92
  float v345 = v344 ? v341 : v339;
  // pto: %pto91, %pto93
  int32_t v346 = v344 ? (int32_t) ((uint32_t) v342 + (uint32_t) v175) : v340;
  pipe_barrier(PIPE_ALL);
  // pto: %pto94
  float v347 = v283.GetValue(v184);
  // pto: %pto95
  int32_t v348 = v281.GetValue(v184);
  // pto: %pto96
  bool v349 = v347 != v347 || v345 != v345;
  // pto: %pto96
  bool v350 = (v347 == v347 && v345 == v345) && v347 > v345;
  // pto: %pto99
  float v351 = v350 ? v347 : v345;
  // pto: %pto98, %pto100
  int32_t v352 = v350 ? (int32_t) ((uint32_t) v348 + (uint32_t) v174) : v346;
  pipe_barrier(PIPE_ALL);
  // pto: %pto101
  float v353 = v292.GetValue(v184);
  // pto: %pto102
  int32_t v354 = v290.GetValue(v184);
  // pto: %pto103
  bool v355 = v353 != v353 || v351 != v351;
  // pto: %pto103, %pto105, %pto107
  int32_t v356 = (v353 == v353 && v351 == v351) && v353 > v351 ? (int32_t) ((uint32_t) v354 + (uint32_t) v173) : v352;
  // pto: %pto108
  int64_t v357 = (int64_t) v356;
  v208.SetValue(v357, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  // pto: %pto110
  __gm__ int32_t* v358 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto110
  pto::Shape<1, 1, 1, 1, 1> v359 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto110
  pto::Stride<1, 1, 1, 1, 1> v360 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto110
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v361 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v358, v359, v360);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  TSTORE(v361, v208);
  // pto: %pto111
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v362;
  // pto: %pto111
  uint64_t v363 = (uint64_t) v149;
  TASSIGN(v362, v363);
  // pto: %pto112
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v364;
  // pto: %pto112
  uint64_t v365 = (uint64_t) v148;
  TASSIGN(v364, v365);
  // pto: %pto113
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v366;
  // pto: %pto113
  uint64_t v367 = (uint64_t) v147;
  TASSIGN(v366, v367);
  // pto: %pto114
  __gm__ float* v368 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto114
  unsigned v369 = 129280;
  // pto: %pto114
  pto::Shape<1, 1, 1, 1, 12928> v370 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto114
  pto::Stride<129280, 129280, 129280, 129280, 1> v371 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto114
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v372 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v368 + v369, v370, v371);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v372);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v364, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v366, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto115
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v373;
  // pto: %pto115
  uint64_t v374 = (uint64_t) v146;
  TASSIGN(v373, v374);
  // pto: %pto116
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v375;
  // pto: %pto116
  uint64_t v376 = (uint64_t) v145;
  TASSIGN(v375, v376);
  // pto: %pto117
  __gm__ float* v377 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto117
  unsigned v378 = 142208;
  // pto: %pto117
  pto::Shape<1, 1, 1, 1, 12928> v379 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto117
  pto::Stride<129280, 129280, 129280, 129280, 1> v380 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto117
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v381 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v377 + v378, v379, v380);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v381);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v373, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v375, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto118
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v382;
  // pto: %pto118
  uint64_t v383 = (uint64_t) v144;
  TASSIGN(v382, v383);
  // pto: %pto119
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v384;
  // pto: %pto119
  uint64_t v385 = (uint64_t) v143;
  TASSIGN(v384, v385);
  // pto: %pto120
  __gm__ float* v386 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto120
  unsigned v387 = 155136;
  // pto: %pto120
  pto::Shape<1, 1, 1, 1, 12928> v388 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto120
  pto::Stride<129280, 129280, 129280, 129280, 1> v389 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto120
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v390 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v386 + v387, v388, v389);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v390);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v382, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v384, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto121
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v391;
  // pto: %pto121
  uint64_t v392 = (uint64_t) v142;
  TASSIGN(v391, v392);
  // pto: %pto122
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v393;
  // pto: %pto122
  uint64_t v394 = (uint64_t) v141;
  TASSIGN(v393, v394);
  // pto: %pto123
  __gm__ float* v395 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto123
  unsigned v396 = 168064;
  // pto: %pto123
  pto::Shape<1, 1, 1, 1, 12928> v397 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto123
  pto::Stride<129280, 129280, 129280, 129280, 1> v398 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto123
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v399 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v395 + v396, v397, v398);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v399);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v391, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v393, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto124
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v400;
  // pto: %pto124
  uint64_t v401 = (uint64_t) v140;
  TASSIGN(v400, v401);
  // pto: %pto125
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v402;
  // pto: %pto125
  uint64_t v403 = (uint64_t) v139;
  TASSIGN(v402, v403);
  // pto: %pto126
  __gm__ float* v404 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto126
  unsigned v405 = 180992;
  // pto: %pto126
  pto::Shape<1, 1, 1, 1, 12928> v406 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto126
  pto::Stride<129280, 129280, 129280, 129280, 1> v407 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto126
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v408 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v404 + v405, v406, v407);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v408);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v400, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v402, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto127
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v409;
  // pto: %pto127
  uint64_t v410 = (uint64_t) v138;
  TASSIGN(v409, v410);
  // pto: %pto128
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v411;
  // pto: %pto128
  uint64_t v412 = (uint64_t) v137;
  TASSIGN(v411, v412);
  // pto: %pto129
  __gm__ float* v413 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto129
  unsigned v414 = 193920;
  // pto: %pto129
  pto::Shape<1, 1, 1, 1, 12928> v415 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto129
  pto::Stride<129280, 129280, 129280, 129280, 1> v416 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto129
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v417 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v413 + v414, v415, v416);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v417);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v409, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v411, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto130
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v418;
  // pto: %pto130
  uint64_t v419 = (uint64_t) v136;
  TASSIGN(v418, v419);
  // pto: %pto131
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v420;
  // pto: %pto131
  uint64_t v421 = (uint64_t) v135;
  TASSIGN(v420, v421);
  // pto: %pto132
  __gm__ float* v422 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto132
  unsigned v423 = 206848;
  // pto: %pto132
  pto::Shape<1, 1, 1, 1, 12928> v424 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto132
  pto::Stride<129280, 129280, 129280, 129280, 1> v425 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto132
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v426 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v422 + v423, v424, v425);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v426);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v418, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v420, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto133
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v427;
  // pto: %pto133
  uint64_t v428 = (uint64_t) v134;
  TASSIGN(v427, v428);
  // pto: %pto134
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v429;
  // pto: %pto134
  uint64_t v430 = (uint64_t) v133;
  TASSIGN(v429, v430);
  // pto: %pto135
  __gm__ float* v431 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto135
  unsigned v432 = 219776;
  // pto: %pto135
  pto::Shape<1, 1, 1, 1, 12928> v433 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto135
  pto::Stride<129280, 129280, 129280, 129280, 1> v434 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto135
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v435 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v431 + v432, v433, v434);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v435);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v427, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v429, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto136
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v436;
  // pto: %pto136
  uint64_t v437 = (uint64_t) v132;
  TASSIGN(v436, v437);
  // pto: %pto137
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v438;
  // pto: %pto137
  uint64_t v439 = (uint64_t) v131;
  TASSIGN(v438, v439);
  // pto: %pto138
  __gm__ float* v440 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto138
  unsigned v441 = 232704;
  // pto: %pto138
  pto::Shape<1, 1, 1, 1, 12928> v442 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto138
  pto::Stride<129280, 129280, 129280, 129280, 1> v443 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto138
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v444 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v440 + v441, v442, v443);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v444);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v436, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v438, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto139
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v445;
  // pto: %pto139
  uint64_t v446 = (uint64_t) v130;
  TASSIGN(v445, v446);
  // pto: %pto140
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v447;
  // pto: %pto140
  uint64_t v448 = (uint64_t) v129;
  TASSIGN(v447, v448);
  // pto: %pto141
  __gm__ float* v449 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto141
  unsigned v450 = 245632;
  // pto: %pto141
  pto::Shape<1, 1, 1, 1, 12928> v451 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto141
  pto::Stride<129280, 129280, 129280, 129280, 1> v452 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto141
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v453 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v449 + v450, v451, v452);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v453);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v445, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v447, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto145
  float v454 = v366.GetValue(v184);
  // pto: %pto146
  int32_t v455 = v364.GetValue(v184);
  // pto: %pto147
  bool v456 = v454 != v454 || v183 != v183;
  // pto: %pto147
  bool v457 = (v454 == v454 && v183 == v183) && v454 > v183;
  // pto: %pto150
  float v458 = v457 ? v454 : v183;
  // pto: %pto151
  int32_t v459 = v457 ? v455 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto152
  float v460 = v375.GetValue(v184);
  // pto: %pto153
  int32_t v461 = v373.GetValue(v184);
  // pto: %pto154
  bool v462 = v460 != v460 || v458 != v458;
  // pto: %pto154
  bool v463 = (v460 == v460 && v458 == v458) && v460 > v458;
  // pto: %pto157
  float v464 = v463 ? v460 : v458;
  // pto: %pto156, %pto158
  int32_t v465 = v463 ? (int32_t) ((uint32_t) v461 + (uint32_t) v181) : v459;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto159
  float v466 = v384.GetValue(v184);
  // pto: %pto160
  int32_t v467 = v382.GetValue(v184);
  // pto: %pto161
  bool v468 = v466 != v466 || v464 != v464;
  // pto: %pto161
  bool v469 = (v466 == v466 && v464 == v464) && v466 > v464;
  // pto: %pto164
  float v470 = v469 ? v466 : v464;
  // pto: %pto163, %pto165
  int32_t v471 = v469 ? (int32_t) ((uint32_t) v467 + (uint32_t) v180) : v465;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto166
  float v472 = v393.GetValue(v184);
  // pto: %pto167
  int32_t v473 = v391.GetValue(v184);
  // pto: %pto168
  bool v474 = v472 != v472 || v470 != v470;
  // pto: %pto168
  bool v475 = (v472 == v472 && v470 == v470) && v472 > v470;
  // pto: %pto171
  float v476 = v475 ? v472 : v470;
  // pto: %pto170, %pto172
  int32_t v477 = v475 ? (int32_t) ((uint32_t) v473 + (uint32_t) v179) : v471;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto173
  float v478 = v402.GetValue(v184);
  // pto: %pto174
  int32_t v479 = v400.GetValue(v184);
  // pto: %pto175
  bool v480 = v478 != v478 || v476 != v476;
  // pto: %pto175
  bool v481 = (v478 == v478 && v476 == v476) && v478 > v476;
  // pto: %pto178
  float v482 = v481 ? v478 : v476;
  // pto: %pto177, %pto179
  int32_t v483 = v481 ? (int32_t) ((uint32_t) v479 + (uint32_t) v178) : v477;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto180
  float v484 = v411.GetValue(v184);
  // pto: %pto181
  int32_t v485 = v409.GetValue(v184);
  // pto: %pto182
  bool v486 = v484 != v484 || v482 != v482;
  // pto: %pto182
  bool v487 = (v484 == v484 && v482 == v482) && v484 > v482;
  // pto: %pto185
  float v488 = v487 ? v484 : v482;
  // pto: %pto184, %pto186
  int32_t v489 = v487 ? (int32_t) ((uint32_t) v485 + (uint32_t) v177) : v483;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto187
  float v490 = v420.GetValue(v184);
  // pto: %pto188
  int32_t v491 = v418.GetValue(v184);
  // pto: %pto189
  bool v492 = v490 != v490 || v488 != v488;
  // pto: %pto189
  bool v493 = (v490 == v490 && v488 == v488) && v490 > v488;
  // pto: %pto192
  float v494 = v493 ? v490 : v488;
  // pto: %pto191, %pto193
  int32_t v495 = v493 ? (int32_t) ((uint32_t) v491 + (uint32_t) v176) : v489;
  pipe_barrier(PIPE_ALL);
  // pto: %pto194
  float v496 = v429.GetValue(v184);
  // pto: %pto195
  int32_t v497 = v427.GetValue(v184);
  // pto: %pto196
  bool v498 = v496 != v496 || v494 != v494;
  // pto: %pto196
  bool v499 = (v496 == v496 && v494 == v494) && v496 > v494;
  // pto: %pto199
  float v500 = v499 ? v496 : v494;
  // pto: %pto198, %pto200
  int32_t v501 = v499 ? (int32_t) ((uint32_t) v497 + (uint32_t) v175) : v495;
  pipe_barrier(PIPE_ALL);
  // pto: %pto201
  float v502 = v438.GetValue(v184);
  // pto: %pto202
  int32_t v503 = v436.GetValue(v184);
  // pto: %pto203
  bool v504 = v502 != v502 || v500 != v500;
  // pto: %pto203
  bool v505 = (v502 == v502 && v500 == v500) && v502 > v500;
  // pto: %pto206
  float v506 = v505 ? v502 : v500;
  // pto: %pto205, %pto207
  int32_t v507 = v505 ? (int32_t) ((uint32_t) v503 + (uint32_t) v174) : v501;
  pipe_barrier(PIPE_ALL);
  // pto: %pto208
  float v508 = v447.GetValue(v184);
  // pto: %pto209
  int32_t v509 = v445.GetValue(v184);
  // pto: %pto210
  bool v510 = v508 != v508 || v506 != v506;
  // pto: %pto210, %pto212, %pto214
  int32_t v511 = (v508 == v508 && v506 == v506) && v508 > v506 ? (int32_t) ((uint32_t) v509 + (uint32_t) v173) : v507;
  // pto: %pto215
  int64_t v512 = (int64_t) v511;
  v362.SetValue(v512, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
  // pto: %pto217
  __gm__ int32_t* v513 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto217
  unsigned v514 = 1;
  // pto: %pto217
  pto::Shape<1, 1, 1, 1, 1> v515 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto217
  pto::Stride<1, 1, 1, 1, 1> v516 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto217
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v517 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v513 + v514, v515, v516);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v517, v362);
  // pto: %pto218
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v518;
  // pto: %pto218
  uint64_t v519 = (uint64_t) v128;
  TASSIGN(v518, v519);
  // pto: %pto219
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v520;
  // pto: %pto219
  uint64_t v521 = (uint64_t) v127;
  TASSIGN(v520, v521);
  // pto: %pto220
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v522;
  // pto: %pto220
  uint64_t v523 = (uint64_t) v126;
  TASSIGN(v522, v523);
  // pto: %pto221
  __gm__ float* v524 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto221
  unsigned v525 = 258560;
  // pto: %pto221
  pto::Shape<1, 1, 1, 1, 12928> v526 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto221
  pto::Stride<129280, 129280, 129280, 129280, 1> v527 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto221
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v528 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v524 + v525, v526, v527);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v528);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v520, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v522, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto222
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v529;
  // pto: %pto222
  uint64_t v530 = (uint64_t) v125;
  TASSIGN(v529, v530);
  // pto: %pto223
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v531;
  // pto: %pto223
  uint64_t v532 = (uint64_t) v124;
  TASSIGN(v531, v532);
  // pto: %pto224
  __gm__ float* v533 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto224
  unsigned v534 = 271488;
  // pto: %pto224
  pto::Shape<1, 1, 1, 1, 12928> v535 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto224
  pto::Stride<129280, 129280, 129280, 129280, 1> v536 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto224
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v537 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v533 + v534, v535, v536);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v537);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v529, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v531, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto225
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v538;
  // pto: %pto225
  uint64_t v539 = (uint64_t) v123;
  TASSIGN(v538, v539);
  // pto: %pto226
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v540;
  // pto: %pto226
  uint64_t v541 = (uint64_t) v122;
  TASSIGN(v540, v541);
  // pto: %pto227
  __gm__ float* v542 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto227
  unsigned v543 = 284416;
  // pto: %pto227
  pto::Shape<1, 1, 1, 1, 12928> v544 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto227
  pto::Stride<129280, 129280, 129280, 129280, 1> v545 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto227
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v546 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v542 + v543, v544, v545);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v546);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v538, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v540, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto228
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v547;
  // pto: %pto228
  uint64_t v548 = (uint64_t) v121;
  TASSIGN(v547, v548);
  // pto: %pto229
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v549;
  // pto: %pto229
  uint64_t v550 = (uint64_t) v120;
  TASSIGN(v549, v550);
  // pto: %pto230
  __gm__ float* v551 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto230
  unsigned v552 = 297344;
  // pto: %pto230
  pto::Shape<1, 1, 1, 1, 12928> v553 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto230
  pto::Stride<129280, 129280, 129280, 129280, 1> v554 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto230
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v555 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v551 + v552, v553, v554);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v555);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v547, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v549, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto231
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v556;
  // pto: %pto231
  uint64_t v557 = (uint64_t) v119;
  TASSIGN(v556, v557);
  // pto: %pto232
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v558;
  // pto: %pto232
  uint64_t v559 = (uint64_t) v118;
  TASSIGN(v558, v559);
  // pto: %pto233
  __gm__ float* v560 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto233
  unsigned v561 = 310272;
  // pto: %pto233
  pto::Shape<1, 1, 1, 1, 12928> v562 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto233
  pto::Stride<129280, 129280, 129280, 129280, 1> v563 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto233
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v564 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v560 + v561, v562, v563);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v564);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v556, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v558, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto234
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v565;
  // pto: %pto234
  uint64_t v566 = (uint64_t) v117;
  TASSIGN(v565, v566);
  // pto: %pto235
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v567;
  // pto: %pto235
  uint64_t v568 = (uint64_t) v116;
  TASSIGN(v567, v568);
  // pto: %pto236
  __gm__ float* v569 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto236
  unsigned v570 = 323200;
  // pto: %pto236
  pto::Shape<1, 1, 1, 1, 12928> v571 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto236
  pto::Stride<129280, 129280, 129280, 129280, 1> v572 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto236
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v573 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v569 + v570, v571, v572);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v573);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v565, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v567, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto237
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v574;
  // pto: %pto237
  uint64_t v575 = (uint64_t) v115;
  TASSIGN(v574, v575);
  // pto: %pto238
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v576;
  // pto: %pto238
  uint64_t v577 = (uint64_t) v114;
  TASSIGN(v576, v577);
  // pto: %pto239
  __gm__ float* v578 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto239
  unsigned v579 = 336128;
  // pto: %pto239
  pto::Shape<1, 1, 1, 1, 12928> v580 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto239
  pto::Stride<129280, 129280, 129280, 129280, 1> v581 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto239
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v582 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v578 + v579, v580, v581);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v582);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v574, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v576, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto240
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v583;
  // pto: %pto240
  uint64_t v584 = (uint64_t) v113;
  TASSIGN(v583, v584);
  // pto: %pto241
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v585;
  // pto: %pto241
  uint64_t v586 = (uint64_t) v112;
  TASSIGN(v585, v586);
  // pto: %pto242
  __gm__ float* v587 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto242
  unsigned v588 = 349056;
  // pto: %pto242
  pto::Shape<1, 1, 1, 1, 12928> v589 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto242
  pto::Stride<129280, 129280, 129280, 129280, 1> v590 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto242
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v591 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v587 + v588, v589, v590);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v591);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v583, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v585, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto243
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v592;
  // pto: %pto243
  uint64_t v593 = (uint64_t) v111;
  TASSIGN(v592, v593);
  // pto: %pto244
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v594;
  // pto: %pto244
  uint64_t v595 = (uint64_t) v110;
  TASSIGN(v594, v595);
  // pto: %pto245
  __gm__ float* v596 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto245
  unsigned v597 = 361984;
  // pto: %pto245
  pto::Shape<1, 1, 1, 1, 12928> v598 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto245
  pto::Stride<129280, 129280, 129280, 129280, 1> v599 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto245
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v600 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v596 + v597, v598, v599);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v600);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v592, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v594, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto246
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v601;
  // pto: %pto246
  uint64_t v602 = (uint64_t) v109;
  TASSIGN(v601, v602);
  // pto: %pto247
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v603;
  // pto: %pto247
  uint64_t v604 = (uint64_t) v108;
  TASSIGN(v603, v604);
  // pto: %pto248
  __gm__ float* v605 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto248
  unsigned v606 = 374912;
  // pto: %pto248
  pto::Shape<1, 1, 1, 1, 12928> v607 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto248
  pto::Stride<129280, 129280, 129280, 129280, 1> v608 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto248
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v609 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v605 + v606, v607, v608);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v609);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v601, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v603, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto252
  float v610 = v522.GetValue(v184);
  // pto: %pto253
  int32_t v611 = v520.GetValue(v184);
  // pto: %pto254
  bool v612 = v610 != v610 || v183 != v183;
  // pto: %pto254
  bool v613 = (v610 == v610 && v183 == v183) && v610 > v183;
  // pto: %pto257
  float v614 = v613 ? v610 : v183;
  // pto: %pto258
  int32_t v615 = v613 ? v611 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto259
  float v616 = v531.GetValue(v184);
  // pto: %pto260
  int32_t v617 = v529.GetValue(v184);
  // pto: %pto261
  bool v618 = v616 != v616 || v614 != v614;
  // pto: %pto261
  bool v619 = (v616 == v616 && v614 == v614) && v616 > v614;
  // pto: %pto264
  float v620 = v619 ? v616 : v614;
  // pto: %pto263, %pto265
  int32_t v621 = v619 ? (int32_t) ((uint32_t) v617 + (uint32_t) v181) : v615;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto266
  float v622 = v540.GetValue(v184);
  // pto: %pto267
  int32_t v623 = v538.GetValue(v184);
  // pto: %pto268
  bool v624 = v622 != v622 || v620 != v620;
  // pto: %pto268
  bool v625 = (v622 == v622 && v620 == v620) && v622 > v620;
  // pto: %pto271
  float v626 = v625 ? v622 : v620;
  // pto: %pto270, %pto272
  int32_t v627 = v625 ? (int32_t) ((uint32_t) v623 + (uint32_t) v180) : v621;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto273
  float v628 = v549.GetValue(v184);
  // pto: %pto274
  int32_t v629 = v547.GetValue(v184);
  // pto: %pto275
  bool v630 = v628 != v628 || v626 != v626;
  // pto: %pto275
  bool v631 = (v628 == v628 && v626 == v626) && v628 > v626;
  // pto: %pto278
  float v632 = v631 ? v628 : v626;
  // pto: %pto277, %pto279
  int32_t v633 = v631 ? (int32_t) ((uint32_t) v629 + (uint32_t) v179) : v627;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto280
  float v634 = v558.GetValue(v184);
  // pto: %pto281
  int32_t v635 = v556.GetValue(v184);
  // pto: %pto282
  bool v636 = v634 != v634 || v632 != v632;
  // pto: %pto282
  bool v637 = (v634 == v634 && v632 == v632) && v634 > v632;
  // pto: %pto285
  float v638 = v637 ? v634 : v632;
  // pto: %pto284, %pto286
  int32_t v639 = v637 ? (int32_t) ((uint32_t) v635 + (uint32_t) v178) : v633;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto287
  float v640 = v567.GetValue(v184);
  // pto: %pto288
  int32_t v641 = v565.GetValue(v184);
  // pto: %pto289
  bool v642 = v640 != v640 || v638 != v638;
  // pto: %pto289
  bool v643 = (v640 == v640 && v638 == v638) && v640 > v638;
  // pto: %pto292
  float v644 = v643 ? v640 : v638;
  // pto: %pto291, %pto293
  int32_t v645 = v643 ? (int32_t) ((uint32_t) v641 + (uint32_t) v177) : v639;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto294
  float v646 = v576.GetValue(v184);
  // pto: %pto295
  int32_t v647 = v574.GetValue(v184);
  // pto: %pto296
  bool v648 = v646 != v646 || v644 != v644;
  // pto: %pto296
  bool v649 = (v646 == v646 && v644 == v644) && v646 > v644;
  // pto: %pto299
  float v650 = v649 ? v646 : v644;
  // pto: %pto298, %pto300
  int32_t v651 = v649 ? (int32_t) ((uint32_t) v647 + (uint32_t) v176) : v645;
  pipe_barrier(PIPE_ALL);
  // pto: %pto301
  float v652 = v585.GetValue(v184);
  // pto: %pto302
  int32_t v653 = v583.GetValue(v184);
  // pto: %pto303
  bool v654 = v652 != v652 || v650 != v650;
  // pto: %pto303
  bool v655 = (v652 == v652 && v650 == v650) && v652 > v650;
  // pto: %pto306
  float v656 = v655 ? v652 : v650;
  // pto: %pto305, %pto307
  int32_t v657 = v655 ? (int32_t) ((uint32_t) v653 + (uint32_t) v175) : v651;
  pipe_barrier(PIPE_ALL);
  // pto: %pto308
  float v658 = v594.GetValue(v184);
  // pto: %pto309
  int32_t v659 = v592.GetValue(v184);
  // pto: %pto310
  bool v660 = v658 != v658 || v656 != v656;
  // pto: %pto310
  bool v661 = (v658 == v658 && v656 == v656) && v658 > v656;
  // pto: %pto313
  float v662 = v661 ? v658 : v656;
  // pto: %pto312, %pto314
  int32_t v663 = v661 ? (int32_t) ((uint32_t) v659 + (uint32_t) v174) : v657;
  pipe_barrier(PIPE_ALL);
  // pto: %pto315
  float v664 = v603.GetValue(v184);
  // pto: %pto316
  int32_t v665 = v601.GetValue(v184);
  // pto: %pto317
  bool v666 = v664 != v664 || v662 != v662;
  // pto: %pto317, %pto319, %pto321
  int32_t v667 = (v664 == v664 && v662 == v662) && v664 > v662 ? (int32_t) ((uint32_t) v665 + (uint32_t) v173) : v663;
  // pto: %pto322
  int64_t v668 = (int64_t) v667;
  v518.SetValue(v668, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
  // pto: %pto324
  __gm__ int32_t* v669 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto324
  unsigned v670 = 2;
  // pto: %pto324
  pto::Shape<1, 1, 1, 1, 1> v671 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto324
  pto::Stride<1, 1, 1, 1, 1> v672 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto324
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v673 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v669 + v670, v671, v672);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v673, v518);
  // pto: %pto325
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v674;
  // pto: %pto325
  uint64_t v675 = (uint64_t) v107;
  TASSIGN(v674, v675);
  // pto: %pto326
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v676;
  // pto: %pto326
  uint64_t v677 = (uint64_t) v106;
  TASSIGN(v676, v677);
  // pto: %pto327
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v678;
  // pto: %pto327
  uint64_t v679 = (uint64_t) v105;
  TASSIGN(v678, v679);
  // pto: %pto328
  __gm__ float* v680 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto328
  unsigned v681 = 387840;
  // pto: %pto328
  pto::Shape<1, 1, 1, 1, 12928> v682 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto328
  pto::Stride<129280, 129280, 129280, 129280, 1> v683 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto328
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v684 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v680 + v681, v682, v683);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v684);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v676, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v678, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto329
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v685;
  // pto: %pto329
  uint64_t v686 = (uint64_t) v104;
  TASSIGN(v685, v686);
  // pto: %pto330
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v687;
  // pto: %pto330
  uint64_t v688 = (uint64_t) v103;
  TASSIGN(v687, v688);
  // pto: %pto331
  __gm__ float* v689 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto331
  unsigned v690 = 400768;
  // pto: %pto331
  pto::Shape<1, 1, 1, 1, 12928> v691 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto331
  pto::Stride<129280, 129280, 129280, 129280, 1> v692 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto331
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v693 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v689 + v690, v691, v692);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v693);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v685, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v687, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto332
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v694;
  // pto: %pto332
  uint64_t v695 = (uint64_t) v102;
  TASSIGN(v694, v695);
  // pto: %pto333
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v696;
  // pto: %pto333
  uint64_t v697 = (uint64_t) v101;
  TASSIGN(v696, v697);
  // pto: %pto334
  __gm__ float* v698 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto334
  unsigned v699 = 413696;
  // pto: %pto334
  pto::Shape<1, 1, 1, 1, 12928> v700 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto334
  pto::Stride<129280, 129280, 129280, 129280, 1> v701 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto334
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v702 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v698 + v699, v700, v701);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v702);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v694, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v696, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto335
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v703;
  // pto: %pto335
  uint64_t v704 = (uint64_t) v100;
  TASSIGN(v703, v704);
  // pto: %pto336
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v705;
  // pto: %pto336
  uint64_t v706 = (uint64_t) v99;
  TASSIGN(v705, v706);
  // pto: %pto337
  __gm__ float* v707 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto337
  unsigned v708 = 426624;
  // pto: %pto337
  pto::Shape<1, 1, 1, 1, 12928> v709 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto337
  pto::Stride<129280, 129280, 129280, 129280, 1> v710 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto337
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v711 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v707 + v708, v709, v710);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v711);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v703, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v705, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto338
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v712;
  // pto: %pto338
  uint64_t v713 = (uint64_t) v98;
  TASSIGN(v712, v713);
  // pto: %pto339
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v714;
  // pto: %pto339
  uint64_t v715 = (uint64_t) v97;
  TASSIGN(v714, v715);
  // pto: %pto340
  __gm__ float* v716 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto340
  unsigned v717 = 439552;
  // pto: %pto340
  pto::Shape<1, 1, 1, 1, 12928> v718 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto340
  pto::Stride<129280, 129280, 129280, 129280, 1> v719 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto340
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v720 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v716 + v717, v718, v719);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v720);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v712, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v714, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto341
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v721;
  // pto: %pto341
  uint64_t v722 = (uint64_t) v96;
  TASSIGN(v721, v722);
  // pto: %pto342
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v723;
  // pto: %pto342
  uint64_t v724 = (uint64_t) v95;
  TASSIGN(v723, v724);
  // pto: %pto343
  __gm__ float* v725 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto343
  unsigned v726 = 452480;
  // pto: %pto343
  pto::Shape<1, 1, 1, 1, 12928> v727 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto343
  pto::Stride<129280, 129280, 129280, 129280, 1> v728 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto343
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v729 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v725 + v726, v727, v728);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v729);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v721, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v723, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto344
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v730;
  // pto: %pto344
  uint64_t v731 = (uint64_t) v94;
  TASSIGN(v730, v731);
  // pto: %pto345
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v732;
  // pto: %pto345
  uint64_t v733 = (uint64_t) v93;
  TASSIGN(v732, v733);
  // pto: %pto346
  __gm__ float* v734 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto346
  unsigned v735 = 465408;
  // pto: %pto346
  pto::Shape<1, 1, 1, 1, 12928> v736 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto346
  pto::Stride<129280, 129280, 129280, 129280, 1> v737 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto346
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v738 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v734 + v735, v736, v737);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v738);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v730, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v732, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto347
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v739;
  // pto: %pto347
  uint64_t v740 = (uint64_t) v92;
  TASSIGN(v739, v740);
  // pto: %pto348
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v741;
  // pto: %pto348
  uint64_t v742 = (uint64_t) v91;
  TASSIGN(v741, v742);
  // pto: %pto349
  __gm__ float* v743 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto349
  unsigned v744 = 478336;
  // pto: %pto349
  pto::Shape<1, 1, 1, 1, 12928> v745 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto349
  pto::Stride<129280, 129280, 129280, 129280, 1> v746 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto349
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v747 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v743 + v744, v745, v746);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v747);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v739, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v741, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto350
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v748;
  // pto: %pto350
  uint64_t v749 = (uint64_t) v90;
  TASSIGN(v748, v749);
  // pto: %pto351
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v750;
  // pto: %pto351
  uint64_t v751 = (uint64_t) v89;
  TASSIGN(v750, v751);
  // pto: %pto352
  __gm__ float* v752 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto352
  unsigned v753 = 491264;
  // pto: %pto352
  pto::Shape<1, 1, 1, 1, 12928> v754 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto352
  pto::Stride<129280, 129280, 129280, 129280, 1> v755 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto352
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v756 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v752 + v753, v754, v755);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v756);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v748, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v750, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto353
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v757;
  // pto: %pto353
  uint64_t v758 = (uint64_t) v88;
  TASSIGN(v757, v758);
  // pto: %pto354
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v759;
  // pto: %pto354
  uint64_t v760 = (uint64_t) v87;
  TASSIGN(v759, v760);
  // pto: %pto355
  __gm__ float* v761 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto355
  unsigned v762 = 504192;
  // pto: %pto355
  pto::Shape<1, 1, 1, 1, 12928> v763 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto355
  pto::Stride<129280, 129280, 129280, 129280, 1> v764 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto355
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v765 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v761 + v762, v763, v764);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v765);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v757, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v759, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto359
  float v766 = v678.GetValue(v184);
  // pto: %pto360
  int32_t v767 = v676.GetValue(v184);
  // pto: %pto361
  bool v768 = v766 != v766 || v183 != v183;
  // pto: %pto361
  bool v769 = (v766 == v766 && v183 == v183) && v766 > v183;
  // pto: %pto364
  float v770 = v769 ? v766 : v183;
  // pto: %pto365
  int32_t v771 = v769 ? v767 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto366
  float v772 = v687.GetValue(v184);
  // pto: %pto367
  int32_t v773 = v685.GetValue(v184);
  // pto: %pto368
  bool v774 = v772 != v772 || v770 != v770;
  // pto: %pto368
  bool v775 = (v772 == v772 && v770 == v770) && v772 > v770;
  // pto: %pto371
  float v776 = v775 ? v772 : v770;
  // pto: %pto370, %pto372
  int32_t v777 = v775 ? (int32_t) ((uint32_t) v773 + (uint32_t) v181) : v771;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto373
  float v778 = v696.GetValue(v184);
  // pto: %pto374
  int32_t v779 = v694.GetValue(v184);
  // pto: %pto375
  bool v780 = v778 != v778 || v776 != v776;
  // pto: %pto375
  bool v781 = (v778 == v778 && v776 == v776) && v778 > v776;
  // pto: %pto378
  float v782 = v781 ? v778 : v776;
  // pto: %pto377, %pto379
  int32_t v783 = v781 ? (int32_t) ((uint32_t) v779 + (uint32_t) v180) : v777;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto380
  float v784 = v705.GetValue(v184);
  // pto: %pto381
  int32_t v785 = v703.GetValue(v184);
  // pto: %pto382
  bool v786 = v784 != v784 || v782 != v782;
  // pto: %pto382
  bool v787 = (v784 == v784 && v782 == v782) && v784 > v782;
  // pto: %pto385
  float v788 = v787 ? v784 : v782;
  // pto: %pto384, %pto386
  int32_t v789 = v787 ? (int32_t) ((uint32_t) v785 + (uint32_t) v179) : v783;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto387
  float v790 = v714.GetValue(v184);
  // pto: %pto388
  int32_t v791 = v712.GetValue(v184);
  // pto: %pto389
  bool v792 = v790 != v790 || v788 != v788;
  // pto: %pto389
  bool v793 = (v790 == v790 && v788 == v788) && v790 > v788;
  // pto: %pto392
  float v794 = v793 ? v790 : v788;
  // pto: %pto391, %pto393
  int32_t v795 = v793 ? (int32_t) ((uint32_t) v791 + (uint32_t) v178) : v789;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto394
  float v796 = v723.GetValue(v184);
  // pto: %pto395
  int32_t v797 = v721.GetValue(v184);
  // pto: %pto396
  bool v798 = v796 != v796 || v794 != v794;
  // pto: %pto396
  bool v799 = (v796 == v796 && v794 == v794) && v796 > v794;
  // pto: %pto399
  float v800 = v799 ? v796 : v794;
  // pto: %pto398, %pto400
  int32_t v801 = v799 ? (int32_t) ((uint32_t) v797 + (uint32_t) v177) : v795;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto401
  float v802 = v732.GetValue(v184);
  // pto: %pto402
  int32_t v803 = v730.GetValue(v184);
  // pto: %pto403
  bool v804 = v802 != v802 || v800 != v800;
  // pto: %pto403
  bool v805 = (v802 == v802 && v800 == v800) && v802 > v800;
  // pto: %pto406
  float v806 = v805 ? v802 : v800;
  // pto: %pto405, %pto407
  int32_t v807 = v805 ? (int32_t) ((uint32_t) v803 + (uint32_t) v176) : v801;
  pipe_barrier(PIPE_ALL);
  // pto: %pto408
  float v808 = v741.GetValue(v184);
  // pto: %pto409
  int32_t v809 = v739.GetValue(v184);
  // pto: %pto410
  bool v810 = v808 != v808 || v806 != v806;
  // pto: %pto410
  bool v811 = (v808 == v808 && v806 == v806) && v808 > v806;
  // pto: %pto413
  float v812 = v811 ? v808 : v806;
  // pto: %pto412, %pto414
  int32_t v813 = v811 ? (int32_t) ((uint32_t) v809 + (uint32_t) v175) : v807;
  pipe_barrier(PIPE_ALL);
  // pto: %pto415
  float v814 = v750.GetValue(v184);
  // pto: %pto416
  int32_t v815 = v748.GetValue(v184);
  // pto: %pto417
  bool v816 = v814 != v814 || v812 != v812;
  // pto: %pto417
  bool v817 = (v814 == v814 && v812 == v812) && v814 > v812;
  // pto: %pto420
  float v818 = v817 ? v814 : v812;
  // pto: %pto419, %pto421
  int32_t v819 = v817 ? (int32_t) ((uint32_t) v815 + (uint32_t) v174) : v813;
  pipe_barrier(PIPE_ALL);
  // pto: %pto422
  float v820 = v759.GetValue(v184);
  // pto: %pto423
  int32_t v821 = v757.GetValue(v184);
  // pto: %pto424
  bool v822 = v820 != v820 || v818 != v818;
  // pto: %pto424, %pto426, %pto428
  int32_t v823 = (v820 == v820 && v818 == v818) && v820 > v818 ? (int32_t) ((uint32_t) v821 + (uint32_t) v173) : v819;
  // pto: %pto429
  int64_t v824 = (int64_t) v823;
  v674.SetValue(v824, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
  // pto: %pto431
  __gm__ int32_t* v825 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto431
  unsigned v826 = 3;
  // pto: %pto431
  pto::Shape<1, 1, 1, 1, 1> v827 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto431
  pto::Stride<1, 1, 1, 1, 1> v828 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto431
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v829 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v825 + v826, v827, v828);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v829, v674);
  // pto: %pto432
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v830;
  // pto: %pto432
  uint64_t v831 = (uint64_t) v86;
  TASSIGN(v830, v831);
  // pto: %pto433
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v832;
  // pto: %pto433
  uint64_t v833 = (uint64_t) v85;
  TASSIGN(v832, v833);
  // pto: %pto434
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v834;
  // pto: %pto434
  uint64_t v835 = (uint64_t) v84;
  TASSIGN(v834, v835);
  // pto: %pto435
  __gm__ float* v836 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto435
  unsigned v837 = 517120;
  // pto: %pto435
  pto::Shape<1, 1, 1, 1, 12928> v838 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto435
  pto::Stride<129280, 129280, 129280, 129280, 1> v839 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto435
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v840 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v836 + v837, v838, v839);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v840);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v832, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v834, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto436
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v841;
  // pto: %pto436
  uint64_t v842 = (uint64_t) v83;
  TASSIGN(v841, v842);
  // pto: %pto437
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v843;
  // pto: %pto437
  uint64_t v844 = (uint64_t) v82;
  TASSIGN(v843, v844);
  // pto: %pto438
  __gm__ float* v845 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto438
  unsigned v846 = 530048;
  // pto: %pto438
  pto::Shape<1, 1, 1, 1, 12928> v847 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto438
  pto::Stride<129280, 129280, 129280, 129280, 1> v848 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto438
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v849 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v845 + v846, v847, v848);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v849);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v841, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v843, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto439
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v850;
  // pto: %pto439
  uint64_t v851 = (uint64_t) v81;
  TASSIGN(v850, v851);
  // pto: %pto440
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v852;
  // pto: %pto440
  uint64_t v853 = (uint64_t) v80;
  TASSIGN(v852, v853);
  // pto: %pto441
  __gm__ float* v854 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto441
  unsigned v855 = 542976;
  // pto: %pto441
  pto::Shape<1, 1, 1, 1, 12928> v856 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto441
  pto::Stride<129280, 129280, 129280, 129280, 1> v857 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto441
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v858 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v854 + v855, v856, v857);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v858);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v850, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v852, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto442
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v859;
  // pto: %pto442
  uint64_t v860 = (uint64_t) v79;
  TASSIGN(v859, v860);
  // pto: %pto443
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v861;
  // pto: %pto443
  uint64_t v862 = (uint64_t) v78;
  TASSIGN(v861, v862);
  // pto: %pto444
  __gm__ float* v863 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto444
  unsigned v864 = 555904;
  // pto: %pto444
  pto::Shape<1, 1, 1, 1, 12928> v865 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto444
  pto::Stride<129280, 129280, 129280, 129280, 1> v866 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto444
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v867 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v863 + v864, v865, v866);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v867);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v859, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v861, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto445
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v868;
  // pto: %pto445
  uint64_t v869 = (uint64_t) v77;
  TASSIGN(v868, v869);
  // pto: %pto446
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v870;
  // pto: %pto446
  uint64_t v871 = (uint64_t) v76;
  TASSIGN(v870, v871);
  // pto: %pto447
  __gm__ float* v872 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto447
  unsigned v873 = 568832;
  // pto: %pto447
  pto::Shape<1, 1, 1, 1, 12928> v874 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto447
  pto::Stride<129280, 129280, 129280, 129280, 1> v875 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto447
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v876 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v872 + v873, v874, v875);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v876);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v868, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v870, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto448
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v877;
  // pto: %pto448
  uint64_t v878 = (uint64_t) v75;
  TASSIGN(v877, v878);
  // pto: %pto449
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v879;
  // pto: %pto449
  uint64_t v880 = (uint64_t) v74;
  TASSIGN(v879, v880);
  // pto: %pto450
  __gm__ float* v881 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto450
  unsigned v882 = 581760;
  // pto: %pto450
  pto::Shape<1, 1, 1, 1, 12928> v883 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto450
  pto::Stride<129280, 129280, 129280, 129280, 1> v884 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto450
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v885 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v881 + v882, v883, v884);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v885);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v877, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v879, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto451
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v886;
  // pto: %pto451
  uint64_t v887 = (uint64_t) v73;
  TASSIGN(v886, v887);
  // pto: %pto452
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v888;
  // pto: %pto452
  uint64_t v889 = (uint64_t) v72;
  TASSIGN(v888, v889);
  // pto: %pto453
  __gm__ float* v890 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto453
  unsigned v891 = 594688;
  // pto: %pto453
  pto::Shape<1, 1, 1, 1, 12928> v892 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto453
  pto::Stride<129280, 129280, 129280, 129280, 1> v893 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto453
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v894 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v890 + v891, v892, v893);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v894);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v886, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v888, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto454
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v895;
  // pto: %pto454
  uint64_t v896 = (uint64_t) v71;
  TASSIGN(v895, v896);
  // pto: %pto455
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v897;
  // pto: %pto455
  uint64_t v898 = (uint64_t) v70;
  TASSIGN(v897, v898);
  // pto: %pto456
  __gm__ float* v899 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto456
  unsigned v900 = 607616;
  // pto: %pto456
  pto::Shape<1, 1, 1, 1, 12928> v901 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto456
  pto::Stride<129280, 129280, 129280, 129280, 1> v902 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto456
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v903 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v899 + v900, v901, v902);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v903);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v895, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v897, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto457
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v904;
  // pto: %pto457
  uint64_t v905 = (uint64_t) v69;
  TASSIGN(v904, v905);
  // pto: %pto458
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v906;
  // pto: %pto458
  uint64_t v907 = (uint64_t) v68;
  TASSIGN(v906, v907);
  // pto: %pto459
  __gm__ float* v908 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto459
  unsigned v909 = 620544;
  // pto: %pto459
  pto::Shape<1, 1, 1, 1, 12928> v910 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto459
  pto::Stride<129280, 129280, 129280, 129280, 1> v911 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto459
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v912 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v908 + v909, v910, v911);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v912);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v904, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v906, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto460
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v913;
  // pto: %pto460
  uint64_t v914 = (uint64_t) v67;
  TASSIGN(v913, v914);
  // pto: %pto461
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v915;
  // pto: %pto461
  uint64_t v916 = (uint64_t) v66;
  TASSIGN(v915, v916);
  // pto: %pto462
  __gm__ float* v917 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto462
  unsigned v918 = 633472;
  // pto: %pto462
  pto::Shape<1, 1, 1, 1, 12928> v919 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto462
  pto::Stride<129280, 129280, 129280, 129280, 1> v920 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto462
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v921 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v917 + v918, v919, v920);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v921);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v913, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v915, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto466
  float v922 = v834.GetValue(v184);
  // pto: %pto467
  int32_t v923 = v832.GetValue(v184);
  // pto: %pto468
  bool v924 = v922 != v922 || v183 != v183;
  // pto: %pto468
  bool v925 = (v922 == v922 && v183 == v183) && v922 > v183;
  // pto: %pto471
  float v926 = v925 ? v922 : v183;
  // pto: %pto472
  int32_t v927 = v925 ? v923 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto473
  float v928 = v843.GetValue(v184);
  // pto: %pto474
  int32_t v929 = v841.GetValue(v184);
  // pto: %pto475
  bool v930 = v928 != v928 || v926 != v926;
  // pto: %pto475
  bool v931 = (v928 == v928 && v926 == v926) && v928 > v926;
  // pto: %pto478
  float v932 = v931 ? v928 : v926;
  // pto: %pto477, %pto479
  int32_t v933 = v931 ? (int32_t) ((uint32_t) v929 + (uint32_t) v181) : v927;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto480
  float v934 = v852.GetValue(v184);
  // pto: %pto481
  int32_t v935 = v850.GetValue(v184);
  // pto: %pto482
  bool v936 = v934 != v934 || v932 != v932;
  // pto: %pto482
  bool v937 = (v934 == v934 && v932 == v932) && v934 > v932;
  // pto: %pto485
  float v938 = v937 ? v934 : v932;
  // pto: %pto484, %pto486
  int32_t v939 = v937 ? (int32_t) ((uint32_t) v935 + (uint32_t) v180) : v933;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto487
  float v940 = v861.GetValue(v184);
  // pto: %pto488
  int32_t v941 = v859.GetValue(v184);
  // pto: %pto489
  bool v942 = v940 != v940 || v938 != v938;
  // pto: %pto489
  bool v943 = (v940 == v940 && v938 == v938) && v940 > v938;
  // pto: %pto492
  float v944 = v943 ? v940 : v938;
  // pto: %pto491, %pto493
  int32_t v945 = v943 ? (int32_t) ((uint32_t) v941 + (uint32_t) v179) : v939;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto494
  float v946 = v870.GetValue(v184);
  // pto: %pto495
  int32_t v947 = v868.GetValue(v184);
  // pto: %pto496
  bool v948 = v946 != v946 || v944 != v944;
  // pto: %pto496
  bool v949 = (v946 == v946 && v944 == v944) && v946 > v944;
  // pto: %pto499
  float v950 = v949 ? v946 : v944;
  // pto: %pto498, %pto500
  int32_t v951 = v949 ? (int32_t) ((uint32_t) v947 + (uint32_t) v178) : v945;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto501
  float v952 = v879.GetValue(v184);
  // pto: %pto502
  int32_t v953 = v877.GetValue(v184);
  // pto: %pto503
  bool v954 = v952 != v952 || v950 != v950;
  // pto: %pto503
  bool v955 = (v952 == v952 && v950 == v950) && v952 > v950;
  // pto: %pto506
  float v956 = v955 ? v952 : v950;
  // pto: %pto505, %pto507
  int32_t v957 = v955 ? (int32_t) ((uint32_t) v953 + (uint32_t) v177) : v951;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto508
  float v958 = v888.GetValue(v184);
  // pto: %pto509
  int32_t v959 = v886.GetValue(v184);
  // pto: %pto510
  bool v960 = v958 != v958 || v956 != v956;
  // pto: %pto510
  bool v961 = (v958 == v958 && v956 == v956) && v958 > v956;
  // pto: %pto513
  float v962 = v961 ? v958 : v956;
  // pto: %pto512, %pto514
  int32_t v963 = v961 ? (int32_t) ((uint32_t) v959 + (uint32_t) v176) : v957;
  pipe_barrier(PIPE_ALL);
  // pto: %pto515
  float v964 = v897.GetValue(v184);
  // pto: %pto516
  int32_t v965 = v895.GetValue(v184);
  // pto: %pto517
  bool v966 = v964 != v964 || v962 != v962;
  // pto: %pto517
  bool v967 = (v964 == v964 && v962 == v962) && v964 > v962;
  // pto: %pto520
  float v968 = v967 ? v964 : v962;
  // pto: %pto519, %pto521
  int32_t v969 = v967 ? (int32_t) ((uint32_t) v965 + (uint32_t) v175) : v963;
  pipe_barrier(PIPE_ALL);
  // pto: %pto522
  float v970 = v906.GetValue(v184);
  // pto: %pto523
  int32_t v971 = v904.GetValue(v184);
  // pto: %pto524
  bool v972 = v970 != v970 || v968 != v968;
  // pto: %pto524
  bool v973 = (v970 == v970 && v968 == v968) && v970 > v968;
  // pto: %pto527
  float v974 = v973 ? v970 : v968;
  // pto: %pto526, %pto528
  int32_t v975 = v973 ? (int32_t) ((uint32_t) v971 + (uint32_t) v174) : v969;
  pipe_barrier(PIPE_ALL);
  // pto: %pto529
  float v976 = v915.GetValue(v184);
  // pto: %pto530
  int32_t v977 = v913.GetValue(v184);
  // pto: %pto531
  bool v978 = v976 != v976 || v974 != v974;
  // pto: %pto531, %pto533, %pto535
  int32_t v979 = (v976 == v976 && v974 == v974) && v976 > v974 ? (int32_t) ((uint32_t) v977 + (uint32_t) v173) : v975;
  // pto: %pto536
  int64_t v980 = (int64_t) v979;
  v830.SetValue(v980, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  // pto: %pto538
  __gm__ int32_t* v981 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto538
  unsigned v982 = 4;
  // pto: %pto538
  pto::Shape<1, 1, 1, 1, 1> v983 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto538
  pto::Stride<1, 1, 1, 1, 1> v984 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto538
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v985 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v981 + v982, v983, v984);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v985, v830);
  // pto: %pto539
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v986;
  // pto: %pto539
  uint64_t v987 = (uint64_t) v65;
  TASSIGN(v986, v987);
  // pto: %pto540
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v988;
  // pto: %pto540
  uint64_t v989 = (uint64_t) v64;
  TASSIGN(v988, v989);
  // pto: %pto541
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v990;
  // pto: %pto541
  uint64_t v991 = (uint64_t) v63;
  TASSIGN(v990, v991);
  // pto: %pto542
  __gm__ float* v992 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto542
  unsigned v993 = 646400;
  // pto: %pto542
  pto::Shape<1, 1, 1, 1, 12928> v994 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto542
  pto::Stride<129280, 129280, 129280, 129280, 1> v995 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto542
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v996 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v992 + v993, v994, v995);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v996);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v988, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v990, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto543
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v997;
  // pto: %pto543
  uint64_t v998 = (uint64_t) v62;
  TASSIGN(v997, v998);
  // pto: %pto544
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v999;
  // pto: %pto544
  uint64_t v1000 = (uint64_t) v61;
  TASSIGN(v999, v1000);
  // pto: %pto545
  __gm__ float* v1001 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto545
  unsigned v1002 = 659328;
  // pto: %pto545
  pto::Shape<1, 1, 1, 1, 12928> v1003 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto545
  pto::Stride<129280, 129280, 129280, 129280, 1> v1004 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto545
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1005 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1001 + v1002, v1003, v1004);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1005);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v997, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v999, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto546
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1006;
  // pto: %pto546
  uint64_t v1007 = (uint64_t) v60;
  TASSIGN(v1006, v1007);
  // pto: %pto547
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1008;
  // pto: %pto547
  uint64_t v1009 = (uint64_t) v59;
  TASSIGN(v1008, v1009);
  // pto: %pto548
  __gm__ float* v1010 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto548
  unsigned v1011 = 672256;
  // pto: %pto548
  pto::Shape<1, 1, 1, 1, 12928> v1012 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto548
  pto::Stride<129280, 129280, 129280, 129280, 1> v1013 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto548
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1014 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1010 + v1011, v1012, v1013);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1014);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1006, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1008, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto549
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1015;
  // pto: %pto549
  uint64_t v1016 = (uint64_t) v58;
  TASSIGN(v1015, v1016);
  // pto: %pto550
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1017;
  // pto: %pto550
  uint64_t v1018 = (uint64_t) v57;
  TASSIGN(v1017, v1018);
  // pto: %pto551
  __gm__ float* v1019 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto551
  unsigned v1020 = 685184;
  // pto: %pto551
  pto::Shape<1, 1, 1, 1, 12928> v1021 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto551
  pto::Stride<129280, 129280, 129280, 129280, 1> v1022 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto551
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1023 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1019 + v1020, v1021, v1022);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1023);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1015, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1017, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto552
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1024;
  // pto: %pto552
  uint64_t v1025 = (uint64_t) v56;
  TASSIGN(v1024, v1025);
  // pto: %pto553
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1026;
  // pto: %pto553
  uint64_t v1027 = (uint64_t) v55;
  TASSIGN(v1026, v1027);
  // pto: %pto554
  __gm__ float* v1028 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto554
  unsigned v1029 = 698112;
  // pto: %pto554
  pto::Shape<1, 1, 1, 1, 12928> v1030 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto554
  pto::Stride<129280, 129280, 129280, 129280, 1> v1031 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto554
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1032 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1028 + v1029, v1030, v1031);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1032);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1024, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1026, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto555
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1033;
  // pto: %pto555
  uint64_t v1034 = (uint64_t) v54;
  TASSIGN(v1033, v1034);
  // pto: %pto556
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1035;
  // pto: %pto556
  uint64_t v1036 = (uint64_t) v53;
  TASSIGN(v1035, v1036);
  // pto: %pto557
  __gm__ float* v1037 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto557
  unsigned v1038 = 711040;
  // pto: %pto557
  pto::Shape<1, 1, 1, 1, 12928> v1039 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto557
  pto::Stride<129280, 129280, 129280, 129280, 1> v1040 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto557
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1041 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1037 + v1038, v1039, v1040);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1041);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1033, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1035, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto558
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1042;
  // pto: %pto558
  uint64_t v1043 = (uint64_t) v52;
  TASSIGN(v1042, v1043);
  // pto: %pto559
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1044;
  // pto: %pto559
  uint64_t v1045 = (uint64_t) v51;
  TASSIGN(v1044, v1045);
  // pto: %pto560
  __gm__ float* v1046 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto560
  unsigned v1047 = 723968;
  // pto: %pto560
  pto::Shape<1, 1, 1, 1, 12928> v1048 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto560
  pto::Stride<129280, 129280, 129280, 129280, 1> v1049 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto560
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1050 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1046 + v1047, v1048, v1049);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1050);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1042, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1044, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto561
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1051;
  // pto: %pto561
  uint64_t v1052 = (uint64_t) v50;
  TASSIGN(v1051, v1052);
  // pto: %pto562
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1053;
  // pto: %pto562
  uint64_t v1054 = (uint64_t) v49;
  TASSIGN(v1053, v1054);
  // pto: %pto563
  __gm__ float* v1055 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto563
  unsigned v1056 = 736896;
  // pto: %pto563
  pto::Shape<1, 1, 1, 1, 12928> v1057 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto563
  pto::Stride<129280, 129280, 129280, 129280, 1> v1058 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto563
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1059 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1055 + v1056, v1057, v1058);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1059);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1051, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1053, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto564
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1060;
  // pto: %pto564
  uint64_t v1061 = (uint64_t) v48;
  TASSIGN(v1060, v1061);
  // pto: %pto565
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1062;
  // pto: %pto565
  uint64_t v1063 = (uint64_t) v47;
  TASSIGN(v1062, v1063);
  // pto: %pto566
  __gm__ float* v1064 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto566
  unsigned v1065 = 749824;
  // pto: %pto566
  pto::Shape<1, 1, 1, 1, 12928> v1066 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto566
  pto::Stride<129280, 129280, 129280, 129280, 1> v1067 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto566
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1068 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1064 + v1065, v1066, v1067);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1068);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1060, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1062, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto567
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1069;
  // pto: %pto567
  uint64_t v1070 = (uint64_t) v46;
  TASSIGN(v1069, v1070);
  // pto: %pto568
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1071;
  // pto: %pto568
  uint64_t v1072 = (uint64_t) v45;
  TASSIGN(v1071, v1072);
  // pto: %pto569
  __gm__ float* v1073 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto569
  unsigned v1074 = 762752;
  // pto: %pto569
  pto::Shape<1, 1, 1, 1, 12928> v1075 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto569
  pto::Stride<129280, 129280, 129280, 129280, 1> v1076 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto569
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1077 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1073 + v1074, v1075, v1076);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1077);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1069, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1071, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto573
  float v1078 = v990.GetValue(v184);
  // pto: %pto574
  int32_t v1079 = v988.GetValue(v184);
  // pto: %pto575
  bool v1080 = v1078 != v1078 || v183 != v183;
  // pto: %pto575
  bool v1081 = (v1078 == v1078 && v183 == v183) && v1078 > v183;
  // pto: %pto578
  float v1082 = v1081 ? v1078 : v183;
  // pto: %pto579
  int32_t v1083 = v1081 ? v1079 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto580
  float v1084 = v999.GetValue(v184);
  // pto: %pto581
  int32_t v1085 = v997.GetValue(v184);
  // pto: %pto582
  bool v1086 = v1084 != v1084 || v1082 != v1082;
  // pto: %pto582
  bool v1087 = (v1084 == v1084 && v1082 == v1082) && v1084 > v1082;
  // pto: %pto585
  float v1088 = v1087 ? v1084 : v1082;
  // pto: %pto584, %pto586
  int32_t v1089 = v1087 ? (int32_t) ((uint32_t) v1085 + (uint32_t) v181) : v1083;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto587
  float v1090 = v1008.GetValue(v184);
  // pto: %pto588
  int32_t v1091 = v1006.GetValue(v184);
  // pto: %pto589
  bool v1092 = v1090 != v1090 || v1088 != v1088;
  // pto: %pto589
  bool v1093 = (v1090 == v1090 && v1088 == v1088) && v1090 > v1088;
  // pto: %pto592
  float v1094 = v1093 ? v1090 : v1088;
  // pto: %pto591, %pto593
  int32_t v1095 = v1093 ? (int32_t) ((uint32_t) v1091 + (uint32_t) v180) : v1089;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto594
  float v1096 = v1017.GetValue(v184);
  // pto: %pto595
  int32_t v1097 = v1015.GetValue(v184);
  // pto: %pto596
  bool v1098 = v1096 != v1096 || v1094 != v1094;
  // pto: %pto596
  bool v1099 = (v1096 == v1096 && v1094 == v1094) && v1096 > v1094;
  // pto: %pto599
  float v1100 = v1099 ? v1096 : v1094;
  // pto: %pto598, %pto600
  int32_t v1101 = v1099 ? (int32_t) ((uint32_t) v1097 + (uint32_t) v179) : v1095;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto601
  float v1102 = v1026.GetValue(v184);
  // pto: %pto602
  int32_t v1103 = v1024.GetValue(v184);
  // pto: %pto603
  bool v1104 = v1102 != v1102 || v1100 != v1100;
  // pto: %pto603
  bool v1105 = (v1102 == v1102 && v1100 == v1100) && v1102 > v1100;
  // pto: %pto606
  float v1106 = v1105 ? v1102 : v1100;
  // pto: %pto605, %pto607
  int32_t v1107 = v1105 ? (int32_t) ((uint32_t) v1103 + (uint32_t) v178) : v1101;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto608
  float v1108 = v1035.GetValue(v184);
  // pto: %pto609
  int32_t v1109 = v1033.GetValue(v184);
  // pto: %pto610
  bool v1110 = v1108 != v1108 || v1106 != v1106;
  // pto: %pto610
  bool v1111 = (v1108 == v1108 && v1106 == v1106) && v1108 > v1106;
  // pto: %pto613
  float v1112 = v1111 ? v1108 : v1106;
  // pto: %pto612, %pto614
  int32_t v1113 = v1111 ? (int32_t) ((uint32_t) v1109 + (uint32_t) v177) : v1107;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto615
  float v1114 = v1044.GetValue(v184);
  // pto: %pto616
  int32_t v1115 = v1042.GetValue(v184);
  // pto: %pto617
  bool v1116 = v1114 != v1114 || v1112 != v1112;
  // pto: %pto617
  bool v1117 = (v1114 == v1114 && v1112 == v1112) && v1114 > v1112;
  // pto: %pto620
  float v1118 = v1117 ? v1114 : v1112;
  // pto: %pto619, %pto621
  int32_t v1119 = v1117 ? (int32_t) ((uint32_t) v1115 + (uint32_t) v176) : v1113;
  pipe_barrier(PIPE_ALL);
  // pto: %pto622
  float v1120 = v1053.GetValue(v184);
  // pto: %pto623
  int32_t v1121 = v1051.GetValue(v184);
  // pto: %pto624
  bool v1122 = v1120 != v1120 || v1118 != v1118;
  // pto: %pto624
  bool v1123 = (v1120 == v1120 && v1118 == v1118) && v1120 > v1118;
  // pto: %pto627
  float v1124 = v1123 ? v1120 : v1118;
  // pto: %pto626, %pto628
  int32_t v1125 = v1123 ? (int32_t) ((uint32_t) v1121 + (uint32_t) v175) : v1119;
  pipe_barrier(PIPE_ALL);
  // pto: %pto629
  float v1126 = v1062.GetValue(v184);
  // pto: %pto630
  int32_t v1127 = v1060.GetValue(v184);
  // pto: %pto631
  bool v1128 = v1126 != v1126 || v1124 != v1124;
  // pto: %pto631
  bool v1129 = (v1126 == v1126 && v1124 == v1124) && v1126 > v1124;
  // pto: %pto634
  float v1130 = v1129 ? v1126 : v1124;
  // pto: %pto633, %pto635
  int32_t v1131 = v1129 ? (int32_t) ((uint32_t) v1127 + (uint32_t) v174) : v1125;
  pipe_barrier(PIPE_ALL);
  // pto: %pto636
  float v1132 = v1071.GetValue(v184);
  // pto: %pto637
  int32_t v1133 = v1069.GetValue(v184);
  // pto: %pto638
  bool v1134 = v1132 != v1132 || v1130 != v1130;
  // pto: %pto638, %pto640, %pto642
  int32_t v1135 = (v1132 == v1132 && v1130 == v1130) && v1132 > v1130 ? (int32_t) ((uint32_t) v1133 + (uint32_t) v173) : v1131;
  // pto: %pto643
  int64_t v1136 = (int64_t) v1135;
  v986.SetValue(v1136, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  // pto: %pto645
  __gm__ int32_t* v1137 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto645
  unsigned v1138 = 5;
  // pto: %pto645
  pto::Shape<1, 1, 1, 1, 1> v1139 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto645
  pto::Stride<1, 1, 1, 1, 1> v1140 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto645
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1141 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1137 + v1138, v1139, v1140);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1141, v986);
  // pto: %pto646
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1142;
  // pto: %pto646
  uint64_t v1143 = (uint64_t) v44;
  TASSIGN(v1142, v1143);
  // pto: %pto647
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1144;
  // pto: %pto647
  uint64_t v1145 = (uint64_t) v43;
  TASSIGN(v1144, v1145);
  // pto: %pto648
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1146;
  // pto: %pto648
  uint64_t v1147 = (uint64_t) v42;
  TASSIGN(v1146, v1147);
  // pto: %pto649
  __gm__ float* v1148 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto649
  unsigned v1149 = 775680;
  // pto: %pto649
  pto::Shape<1, 1, 1, 1, 12928> v1150 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto649
  pto::Stride<129280, 129280, 129280, 129280, 1> v1151 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto649
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1152 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1148 + v1149, v1150, v1151);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1152);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1144, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1146, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto650
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1153;
  // pto: %pto650
  uint64_t v1154 = (uint64_t) v41;
  TASSIGN(v1153, v1154);
  // pto: %pto651
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1155;
  // pto: %pto651
  uint64_t v1156 = (uint64_t) v40;
  TASSIGN(v1155, v1156);
  // pto: %pto652
  __gm__ float* v1157 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto652
  unsigned v1158 = 788608;
  // pto: %pto652
  pto::Shape<1, 1, 1, 1, 12928> v1159 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto652
  pto::Stride<129280, 129280, 129280, 129280, 1> v1160 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto652
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1161 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1157 + v1158, v1159, v1160);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1161);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1153, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1155, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto653
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1162;
  // pto: %pto653
  uint64_t v1163 = (uint64_t) v39;
  TASSIGN(v1162, v1163);
  // pto: %pto654
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1164;
  // pto: %pto654
  uint64_t v1165 = (uint64_t) v38;
  TASSIGN(v1164, v1165);
  // pto: %pto655
  __gm__ float* v1166 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto655
  unsigned v1167 = 801536;
  // pto: %pto655
  pto::Shape<1, 1, 1, 1, 12928> v1168 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto655
  pto::Stride<129280, 129280, 129280, 129280, 1> v1169 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto655
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1170 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1166 + v1167, v1168, v1169);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1170);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1162, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1164, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto656
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1171;
  // pto: %pto656
  uint64_t v1172 = (uint64_t) v37;
  TASSIGN(v1171, v1172);
  // pto: %pto657
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1173;
  // pto: %pto657
  uint64_t v1174 = (uint64_t) v36;
  TASSIGN(v1173, v1174);
  // pto: %pto658
  __gm__ float* v1175 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto658
  unsigned v1176 = 814464;
  // pto: %pto658
  pto::Shape<1, 1, 1, 1, 12928> v1177 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto658
  pto::Stride<129280, 129280, 129280, 129280, 1> v1178 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto658
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1179 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1175 + v1176, v1177, v1178);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1179);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1171, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1173, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto659
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1180;
  // pto: %pto659
  uint64_t v1181 = (uint64_t) v35;
  TASSIGN(v1180, v1181);
  // pto: %pto660
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1182;
  // pto: %pto660
  uint64_t v1183 = (uint64_t) v34;
  TASSIGN(v1182, v1183);
  // pto: %pto661
  __gm__ float* v1184 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto661
  unsigned v1185 = 827392;
  // pto: %pto661
  pto::Shape<1, 1, 1, 1, 12928> v1186 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto661
  pto::Stride<129280, 129280, 129280, 129280, 1> v1187 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto661
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1188 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1184 + v1185, v1186, v1187);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1188);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1180, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1182, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto662
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1189;
  // pto: %pto662
  uint64_t v1190 = (uint64_t) v33;
  TASSIGN(v1189, v1190);
  // pto: %pto663
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1191;
  // pto: %pto663
  uint64_t v1192 = (uint64_t) v32;
  TASSIGN(v1191, v1192);
  // pto: %pto664
  __gm__ float* v1193 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto664
  unsigned v1194 = 840320;
  // pto: %pto664
  pto::Shape<1, 1, 1, 1, 12928> v1195 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto664
  pto::Stride<129280, 129280, 129280, 129280, 1> v1196 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto664
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1197 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1193 + v1194, v1195, v1196);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1197);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1189, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1191, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto665
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1198;
  // pto: %pto665
  uint64_t v1199 = (uint64_t) v31;
  TASSIGN(v1198, v1199);
  // pto: %pto666
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1200;
  // pto: %pto666
  uint64_t v1201 = (uint64_t) v30;
  TASSIGN(v1200, v1201);
  // pto: %pto667
  __gm__ float* v1202 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto667
  unsigned v1203 = 853248;
  // pto: %pto667
  pto::Shape<1, 1, 1, 1, 12928> v1204 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto667
  pto::Stride<129280, 129280, 129280, 129280, 1> v1205 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto667
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1206 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1202 + v1203, v1204, v1205);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1206);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1198, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1200, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto668
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1207;
  // pto: %pto668
  uint64_t v1208 = (uint64_t) v29;
  TASSIGN(v1207, v1208);
  // pto: %pto669
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1209;
  // pto: %pto669
  uint64_t v1210 = (uint64_t) v28;
  TASSIGN(v1209, v1210);
  // pto: %pto670
  __gm__ float* v1211 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto670
  unsigned v1212 = 866176;
  // pto: %pto670
  pto::Shape<1, 1, 1, 1, 12928> v1213 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto670
  pto::Stride<129280, 129280, 129280, 129280, 1> v1214 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto670
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1215 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1211 + v1212, v1213, v1214);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1215);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1207, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1209, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto671
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1216;
  // pto: %pto671
  uint64_t v1217 = (uint64_t) v27;
  TASSIGN(v1216, v1217);
  // pto: %pto672
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1218;
  // pto: %pto672
  uint64_t v1219 = (uint64_t) v26;
  TASSIGN(v1218, v1219);
  // pto: %pto673
  __gm__ float* v1220 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto673
  unsigned v1221 = 879104;
  // pto: %pto673
  pto::Shape<1, 1, 1, 1, 12928> v1222 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto673
  pto::Stride<129280, 129280, 129280, 129280, 1> v1223 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto673
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1224 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1220 + v1221, v1222, v1223);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1224);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1216, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1218, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto674
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1225;
  // pto: %pto674
  uint64_t v1226 = (uint64_t) v25;
  TASSIGN(v1225, v1226);
  // pto: %pto675
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1227;
  // pto: %pto675
  uint64_t v1228 = (uint64_t) v24;
  TASSIGN(v1227, v1228);
  // pto: %pto676
  __gm__ float* v1229 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto676
  unsigned v1230 = 892032;
  // pto: %pto676
  pto::Shape<1, 1, 1, 1, 12928> v1231 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto676
  pto::Stride<129280, 129280, 129280, 129280, 1> v1232 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto676
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1233 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1229 + v1230, v1231, v1232);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1233);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1225, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1227, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto680
  float v1234 = v1146.GetValue(v184);
  // pto: %pto681
  int32_t v1235 = v1144.GetValue(v184);
  // pto: %pto682
  bool v1236 = v1234 != v1234 || v183 != v183;
  // pto: %pto682
  bool v1237 = (v1234 == v1234 && v183 == v183) && v1234 > v183;
  // pto: %pto685
  float v1238 = v1237 ? v1234 : v183;
  // pto: %pto686
  int32_t v1239 = v1237 ? v1235 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto687
  float v1240 = v1155.GetValue(v184);
  // pto: %pto688
  int32_t v1241 = v1153.GetValue(v184);
  // pto: %pto689
  bool v1242 = v1240 != v1240 || v1238 != v1238;
  // pto: %pto689
  bool v1243 = (v1240 == v1240 && v1238 == v1238) && v1240 > v1238;
  // pto: %pto692
  float v1244 = v1243 ? v1240 : v1238;
  // pto: %pto691, %pto693
  int32_t v1245 = v1243 ? (int32_t) ((uint32_t) v1241 + (uint32_t) v181) : v1239;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto694
  float v1246 = v1164.GetValue(v184);
  // pto: %pto695
  int32_t v1247 = v1162.GetValue(v184);
  // pto: %pto696
  bool v1248 = v1246 != v1246 || v1244 != v1244;
  // pto: %pto696
  bool v1249 = (v1246 == v1246 && v1244 == v1244) && v1246 > v1244;
  // pto: %pto699
  float v1250 = v1249 ? v1246 : v1244;
  // pto: %pto698, %pto700
  int32_t v1251 = v1249 ? (int32_t) ((uint32_t) v1247 + (uint32_t) v180) : v1245;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto701
  float v1252 = v1173.GetValue(v184);
  // pto: %pto702
  int32_t v1253 = v1171.GetValue(v184);
  // pto: %pto703
  bool v1254 = v1252 != v1252 || v1250 != v1250;
  // pto: %pto703
  bool v1255 = (v1252 == v1252 && v1250 == v1250) && v1252 > v1250;
  // pto: %pto706
  float v1256 = v1255 ? v1252 : v1250;
  // pto: %pto705, %pto707
  int32_t v1257 = v1255 ? (int32_t) ((uint32_t) v1253 + (uint32_t) v179) : v1251;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto708
  float v1258 = v1182.GetValue(v184);
  // pto: %pto709
  int32_t v1259 = v1180.GetValue(v184);
  // pto: %pto710
  bool v1260 = v1258 != v1258 || v1256 != v1256;
  // pto: %pto710
  bool v1261 = (v1258 == v1258 && v1256 == v1256) && v1258 > v1256;
  // pto: %pto713
  float v1262 = v1261 ? v1258 : v1256;
  // pto: %pto712, %pto714
  int32_t v1263 = v1261 ? (int32_t) ((uint32_t) v1259 + (uint32_t) v178) : v1257;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto715
  float v1264 = v1191.GetValue(v184);
  // pto: %pto716
  int32_t v1265 = v1189.GetValue(v184);
  // pto: %pto717
  bool v1266 = v1264 != v1264 || v1262 != v1262;
  // pto: %pto717
  bool v1267 = (v1264 == v1264 && v1262 == v1262) && v1264 > v1262;
  // pto: %pto720
  float v1268 = v1267 ? v1264 : v1262;
  // pto: %pto719, %pto721
  int32_t v1269 = v1267 ? (int32_t) ((uint32_t) v1265 + (uint32_t) v177) : v1263;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto722
  float v1270 = v1200.GetValue(v184);
  // pto: %pto723
  int32_t v1271 = v1198.GetValue(v184);
  // pto: %pto724
  bool v1272 = v1270 != v1270 || v1268 != v1268;
  // pto: %pto724
  bool v1273 = (v1270 == v1270 && v1268 == v1268) && v1270 > v1268;
  // pto: %pto727
  float v1274 = v1273 ? v1270 : v1268;
  // pto: %pto726, %pto728
  int32_t v1275 = v1273 ? (int32_t) ((uint32_t) v1271 + (uint32_t) v176) : v1269;
  pipe_barrier(PIPE_ALL);
  // pto: %pto729
  float v1276 = v1209.GetValue(v184);
  // pto: %pto730
  int32_t v1277 = v1207.GetValue(v184);
  // pto: %pto731
  bool v1278 = v1276 != v1276 || v1274 != v1274;
  // pto: %pto731
  bool v1279 = (v1276 == v1276 && v1274 == v1274) && v1276 > v1274;
  // pto: %pto734
  float v1280 = v1279 ? v1276 : v1274;
  // pto: %pto733, %pto735
  int32_t v1281 = v1279 ? (int32_t) ((uint32_t) v1277 + (uint32_t) v175) : v1275;
  pipe_barrier(PIPE_ALL);
  // pto: %pto736
  float v1282 = v1218.GetValue(v184);
  // pto: %pto737
  int32_t v1283 = v1216.GetValue(v184);
  // pto: %pto738
  bool v1284 = v1282 != v1282 || v1280 != v1280;
  // pto: %pto738
  bool v1285 = (v1282 == v1282 && v1280 == v1280) && v1282 > v1280;
  // pto: %pto741
  float v1286 = v1285 ? v1282 : v1280;
  // pto: %pto740, %pto742
  int32_t v1287 = v1285 ? (int32_t) ((uint32_t) v1283 + (uint32_t) v174) : v1281;
  pipe_barrier(PIPE_ALL);
  // pto: %pto743
  float v1288 = v1227.GetValue(v184);
  // pto: %pto744
  int32_t v1289 = v1225.GetValue(v184);
  // pto: %pto745
  bool v1290 = v1288 != v1288 || v1286 != v1286;
  // pto: %pto745, %pto747, %pto749
  int32_t v1291 = (v1288 == v1288 && v1286 == v1286) && v1288 > v1286 ? (int32_t) ((uint32_t) v1289 + (uint32_t) v173) : v1287;
  // pto: %pto750
  int64_t v1292 = (int64_t) v1291;
  v1142.SetValue(v1292, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
  // pto: %pto752
  __gm__ int32_t* v1293 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto752
  unsigned v1294 = 6;
  // pto: %pto752
  pto::Shape<1, 1, 1, 1, 1> v1295 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto752
  pto::Stride<1, 1, 1, 1, 1> v1296 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto752
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1297 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1293 + v1294, v1295, v1296);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1297, v1142);
  // pto: %pto753
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1298;
  // pto: %pto753
  uint64_t v1299 = (uint64_t) v23;
  TASSIGN(v1298, v1299);
  // pto: %pto754
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1300;
  // pto: %pto754
  uint64_t v1301 = (uint64_t) v22;
  TASSIGN(v1300, v1301);
  // pto: %pto755
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1302;
  // pto: %pto755
  uint64_t v1303 = (uint64_t) v21;
  TASSIGN(v1302, v1303);
  // pto: %pto756
  __gm__ float* v1304 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto756
  unsigned v1305 = 904960;
  // pto: %pto756
  pto::Shape<1, 1, 1, 1, 12928> v1306 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto756
  pto::Stride<129280, 129280, 129280, 129280, 1> v1307 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto756
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1308 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1304 + v1305, v1306, v1307);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1308);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1300, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1302, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto757
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1309;
  // pto: %pto757
  uint64_t v1310 = (uint64_t) v20;
  TASSIGN(v1309, v1310);
  // pto: %pto758
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1311;
  // pto: %pto758
  uint64_t v1312 = (uint64_t) v19;
  TASSIGN(v1311, v1312);
  // pto: %pto759
  __gm__ float* v1313 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto759
  unsigned v1314 = 917888;
  // pto: %pto759
  pto::Shape<1, 1, 1, 1, 12928> v1315 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto759
  pto::Stride<129280, 129280, 129280, 129280, 1> v1316 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto759
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1317 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1313 + v1314, v1315, v1316);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1317);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1309, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1311, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto760
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1318;
  // pto: %pto760
  uint64_t v1319 = (uint64_t) v18;
  TASSIGN(v1318, v1319);
  // pto: %pto761
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1320;
  // pto: %pto761
  uint64_t v1321 = (uint64_t) v17;
  TASSIGN(v1320, v1321);
  // pto: %pto762
  __gm__ float* v1322 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto762
  unsigned v1323 = 930816;
  // pto: %pto762
  pto::Shape<1, 1, 1, 1, 12928> v1324 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto762
  pto::Stride<129280, 129280, 129280, 129280, 1> v1325 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto762
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1326 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1322 + v1323, v1324, v1325);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1326);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1318, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1320, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto763
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1327;
  // pto: %pto763
  uint64_t v1328 = (uint64_t) v16;
  TASSIGN(v1327, v1328);
  // pto: %pto764
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1329;
  // pto: %pto764
  uint64_t v1330 = (uint64_t) v15;
  TASSIGN(v1329, v1330);
  // pto: %pto765
  __gm__ float* v1331 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto765
  unsigned v1332 = 943744;
  // pto: %pto765
  pto::Shape<1, 1, 1, 1, 12928> v1333 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto765
  pto::Stride<129280, 129280, 129280, 129280, 1> v1334 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto765
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1335 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1331 + v1332, v1333, v1334);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1335);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1327, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1329, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto766
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1336;
  // pto: %pto766
  uint64_t v1337 = (uint64_t) v14;
  TASSIGN(v1336, v1337);
  // pto: %pto767
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1338;
  // pto: %pto767
  uint64_t v1339 = (uint64_t) v13;
  TASSIGN(v1338, v1339);
  // pto: %pto768
  __gm__ float* v1340 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto768
  unsigned v1341 = 956672;
  // pto: %pto768
  pto::Shape<1, 1, 1, 1, 12928> v1342 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto768
  pto::Stride<129280, 129280, 129280, 129280, 1> v1343 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto768
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1344 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1340 + v1341, v1342, v1343);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1344);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1336, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1338, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto769
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1345;
  // pto: %pto769
  uint64_t v1346 = (uint64_t) v12;
  TASSIGN(v1345, v1346);
  // pto: %pto770
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1347;
  // pto: %pto770
  uint64_t v1348 = (uint64_t) v11;
  TASSIGN(v1347, v1348);
  // pto: %pto771
  __gm__ float* v1349 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto771
  unsigned v1350 = 969600;
  // pto: %pto771
  pto::Shape<1, 1, 1, 1, 12928> v1351 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto771
  pto::Stride<129280, 129280, 129280, 129280, 1> v1352 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto771
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1353 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1349 + v1350, v1351, v1352);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1353);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1345, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1347, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto772
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1354;
  // pto: %pto772
  uint64_t v1355 = (uint64_t) v10;
  TASSIGN(v1354, v1355);
  // pto: %pto773
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1356;
  // pto: %pto773
  uint64_t v1357 = (uint64_t) v9;
  TASSIGN(v1356, v1357);
  // pto: %pto774
  __gm__ float* v1358 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto774
  unsigned v1359 = 982528;
  // pto: %pto774
  pto::Shape<1, 1, 1, 1, 12928> v1360 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto774
  pto::Stride<129280, 129280, 129280, 129280, 1> v1361 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto774
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1362 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1358 + v1359, v1360, v1361);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1362);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1354, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1356, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto775
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1363;
  // pto: %pto775
  uint64_t v1364 = (uint64_t) v8;
  TASSIGN(v1363, v1364);
  // pto: %pto776
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1365;
  // pto: %pto776
  uint64_t v1366 = (uint64_t) v7;
  TASSIGN(v1365, v1366);
  // pto: %pto777
  __gm__ float* v1367 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto777
  unsigned v1368 = 995456;
  // pto: %pto777
  pto::Shape<1, 1, 1, 1, 12928> v1369 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto777
  pto::Stride<129280, 129280, 129280, 129280, 1> v1370 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto777
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1371 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1367 + v1368, v1369, v1370);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1371);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1363, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1365, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto778
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1372;
  // pto: %pto778
  uint64_t v1373 = (uint64_t) v6;
  TASSIGN(v1372, v1373);
  // pto: %pto779
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1374;
  // pto: %pto779
  uint64_t v1375 = (uint64_t) v5;
  TASSIGN(v1374, v1375);
  // pto: %pto780
  __gm__ float* v1376 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto780
  unsigned v1377 = 1008384;
  // pto: %pto780
  pto::Shape<1, 1, 1, 1, 12928> v1378 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto780
  pto::Stride<129280, 129280, 129280, 129280, 1> v1379 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto780
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1380 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1376 + v1377, v1378, v1379);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1380);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1372, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1374, v204, v206);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  // pto: %pto781
  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1381;
  // pto: %pto781
  uint64_t v1382 = (uint64_t) v4;
  TASSIGN(v1381, v1382);
  // pto: %pto782
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1383;
  // pto: %pto782
  uint64_t v1384 = (uint64_t) v3;
  TASSIGN(v1383, v1384);
  // pto: %pto783
  __gm__ float* v1385 = PTOAS__GLOBAL_TENSOR_DATA(v195);
  // pto: %pto783
  unsigned v1386 = 1021312;
  // pto: %pto783
  pto::Shape<1, 1, 1, 1, 12928> v1387 = pto::Shape<1, 1, 1, 1, 12928>();
  // pto: %pto783
  pto::Stride<129280, 129280, 129280, 129280, 1> v1388 = pto::Stride<129280, 129280, 129280, 129280, 1>();
  // pto: %pto783
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND> v1389 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 12928>, pto::Stride<129280, 129280, 129280, 129280, 1>, pto::Layout::ND>(v1385 + v1386, v1387, v1388);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v204, v1389);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWARGMAX(v1381, v204, v206);
  pipe_barrier(PIPE_V);
  TROWMAX(v1383, v204, v206);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  // pto: %pto787
  float v1390 = v1302.GetValue(v184);
  // pto: %pto788
  int32_t v1391 = v1300.GetValue(v184);
  // pto: %pto789
  bool v1392 = v1390 != v1390 || v183 != v183;
  // pto: %pto789
  bool v1393 = (v1390 == v1390 && v183 == v183) && v1390 > v183;
  // pto: %pto792
  float v1394 = v1393 ? v1390 : v183;
  // pto: %pto793
  int32_t v1395 = v1393 ? v1391 : v182;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  // pto: %pto794
  float v1396 = v1311.GetValue(v184);
  // pto: %pto795
  int32_t v1397 = v1309.GetValue(v184);
  // pto: %pto796
  bool v1398 = v1396 != v1396 || v1394 != v1394;
  // pto: %pto796
  bool v1399 = (v1396 == v1396 && v1394 == v1394) && v1396 > v1394;
  // pto: %pto799
  float v1400 = v1399 ? v1396 : v1394;
  // pto: %pto798, %pto800
  int32_t v1401 = v1399 ? (int32_t) ((uint32_t) v1397 + (uint32_t) v181) : v1395;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  // pto: %pto801
  float v1402 = v1320.GetValue(v184);
  // pto: %pto802
  int32_t v1403 = v1318.GetValue(v184);
  // pto: %pto803
  bool v1404 = v1402 != v1402 || v1400 != v1400;
  // pto: %pto803
  bool v1405 = (v1402 == v1402 && v1400 == v1400) && v1402 > v1400;
  // pto: %pto806
  float v1406 = v1405 ? v1402 : v1400;
  // pto: %pto805, %pto807
  int32_t v1407 = v1405 ? (int32_t) ((uint32_t) v1403 + (uint32_t) v180) : v1401;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
  // pto: %pto808
  float v1408 = v1329.GetValue(v184);
  // pto: %pto809
  int32_t v1409 = v1327.GetValue(v184);
  // pto: %pto810
  bool v1410 = v1408 != v1408 || v1406 != v1406;
  // pto: %pto810
  bool v1411 = (v1408 == v1408 && v1406 == v1406) && v1408 > v1406;
  // pto: %pto813
  float v1412 = v1411 ? v1408 : v1406;
  // pto: %pto812, %pto814
  int32_t v1413 = v1411 ? (int32_t) ((uint32_t) v1409 + (uint32_t) v179) : v1407;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
  // pto: %pto815
  float v1414 = v1338.GetValue(v184);
  // pto: %pto816
  int32_t v1415 = v1336.GetValue(v184);
  // pto: %pto817
  bool v1416 = v1414 != v1414 || v1412 != v1412;
  // pto: %pto817
  bool v1417 = (v1414 == v1414 && v1412 == v1412) && v1414 > v1412;
  // pto: %pto820
  float v1418 = v1417 ? v1414 : v1412;
  // pto: %pto819, %pto821
  int32_t v1419 = v1417 ? (int32_t) ((uint32_t) v1415 + (uint32_t) v178) : v1413;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  // pto: %pto822
  float v1420 = v1347.GetValue(v184);
  // pto: %pto823
  int32_t v1421 = v1345.GetValue(v184);
  // pto: %pto824
  bool v1422 = v1420 != v1420 || v1418 != v1418;
  // pto: %pto824
  bool v1423 = (v1420 == v1420 && v1418 == v1418) && v1420 > v1418;
  // pto: %pto827
  float v1424 = v1423 ? v1420 : v1418;
  // pto: %pto826, %pto828
  int32_t v1425 = v1423 ? (int32_t) ((uint32_t) v1421 + (uint32_t) v177) : v1419;
  wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  // pto: %pto829
  float v1426 = v1356.GetValue(v184);
  // pto: %pto830
  int32_t v1427 = v1354.GetValue(v184);
  // pto: %pto831
  bool v1428 = v1426 != v1426 || v1424 != v1424;
  // pto: %pto831
  bool v1429 = (v1426 == v1426 && v1424 == v1424) && v1426 > v1424;
  // pto: %pto834
  float v1430 = v1429 ? v1426 : v1424;
  // pto: %pto833, %pto835
  int32_t v1431 = v1429 ? (int32_t) ((uint32_t) v1427 + (uint32_t) v176) : v1425;
  pipe_barrier(PIPE_ALL);
  // pto: %pto836
  float v1432 = v1365.GetValue(v184);
  // pto: %pto837
  int32_t v1433 = v1363.GetValue(v184);
  // pto: %pto838
  bool v1434 = v1432 != v1432 || v1430 != v1430;
  // pto: %pto838
  bool v1435 = (v1432 == v1432 && v1430 == v1430) && v1432 > v1430;
  // pto: %pto841
  float v1436 = v1435 ? v1432 : v1430;
  // pto: %pto840, %pto842
  int32_t v1437 = v1435 ? (int32_t) ((uint32_t) v1433 + (uint32_t) v175) : v1431;
  pipe_barrier(PIPE_ALL);
  // pto: %pto843
  float v1438 = v1374.GetValue(v184);
  // pto: %pto844
  int32_t v1439 = v1372.GetValue(v184);
  // pto: %pto845
  bool v1440 = v1438 != v1438 || v1436 != v1436;
  // pto: %pto845
  bool v1441 = (v1438 == v1438 && v1436 == v1436) && v1438 > v1436;
  // pto: %pto848
  float v1442 = v1441 ? v1438 : v1436;
  // pto: %pto847, %pto849
  int32_t v1443 = v1441 ? (int32_t) ((uint32_t) v1439 + (uint32_t) v174) : v1437;
  pipe_barrier(PIPE_ALL);
  // pto: %pto850
  float v1444 = v1383.GetValue(v184);
  // pto: %pto851
  int32_t v1445 = v1381.GetValue(v184);
  // pto: %pto852
  bool v1446 = v1444 != v1444 || v1442 != v1442;
  // pto: %pto852, %pto854, %pto856
  int32_t v1447 = (v1444 == v1444 && v1442 == v1442) && v1444 > v1442 ? (int32_t) ((uint32_t) v1445 + (uint32_t) v173) : v1443;
  // pto: %pto857
  int64_t v1448 = (int64_t) v1447;
  v1298.SetValue(v1448, v172);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
  // pto: %pto859
  __gm__ int32_t* v1449 = PTOAS__GLOBAL_TENSOR_DATA(v203);
  // pto: %pto859
  unsigned v1450 = 7;
  // pto: %pto859
  pto::Shape<1, 1, 1, 1, 1> v1451 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %pto859
  pto::Stride<1, 1, 1, 1, 1> v1452 = pto::Stride<1, 1, 1, 1, 1>();
  // pto: %pto859
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v1453 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v1449 + v1450, v1451, v1452);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
  pipe_barrier(PIPE_MTE3);
  TSTORE(v1453, v1298);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}