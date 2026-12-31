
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

static __aicore__ void glm53_embedding_4096(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;
  const int64_t v4 = 256;
  const int64_t v5 = 0;
  // pto: %c0
  const int64_t v6 = 0;
  // pto: %c1
  const int64_t v7 = 1;
  // pto: %c8
  const int64_t v8 = 8;
  // pto: %c4096
  const int64_t v9 = 4096;
  // pto: %pto0
  const int64_t v10 = 1;
  // pto: %pto0
  const int64_t v11 = 1;
  // pto: %pto0
  const int64_t v12 = 1;
  // pto: %pto0
  int64_t v13 = v7 * v8;
  // pto: %pto0
  int64_t v14 = v12 * v13;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v15 = pto::Shape<1, 1, 1, -1, -1>(v10, v11, v12, v7, v8);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v16 = pto::Stride<-1, -1, -1, -1, -1>(v11 * v14, v14, v13, v8, v7);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v17 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v15, v16);
  // pto: %pto1
  __gm__ float* v18 = PTOAS__GLOBAL_TENSOR_DATA(v17);
  // pto: %pto1
  pto::Shape<1, 1, 1, 1, 8> v19 = pto::Shape<1, 1, 1, 1, 8>();
  // pto: %pto1
  pto::Stride<8, 8, 8, 8, 1> v20 = pto::Stride<8, 8, 8, 8, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND> v21 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND>(v18, v19, v20);
  // pto: %pto2
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v22;
  // pto: %pto2
  uint64_t v23 = (uint64_t) v5;
  TASSIGN(v22, v23);
  TLOAD(v22, v21);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  // pto: %pto3
  float v24 = v22.GetValue(v6);
  // pto: %pto7
  const int64_t v25 = 1;
  // pto: %pto7
  const int64_t v26 = 1;
  // pto: %pto7
  const int64_t v27 = 1;
  // pto: %pto7
  int64_t v28 = v7 * v9;
  // pto: %pto7
  int64_t v29 = v27 * v28;
  // pto: %pto7
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v7, v9);
  // pto: %pto7
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v9, v7);
  // pto: %pto7
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v30, v31);
  // pto: %pto8
  __gm__ float* v33 = PTOAS__GLOBAL_TENSOR_DATA(v32);
  // pto: %pto8
  const int64_t v34 = 0;
  // pto: %pto8
  pto::Shape<1, 1, 1, 1, 4096> v35 = pto::Shape<1, 1, 1, 1, 4096>();
  // pto: %pto8
  pto::Stride<4096, 4096, 4096, 4096, 1> v36 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  // pto: %pto4, %pto5, %pto6, %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v37 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v33 + (v34 + (int64_t) ((uint64_t) ((int64_t) (int32_t) v24) * (uint64_t) v9)), v35, v36);
  // pto: %pto9
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, 1, 4096, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v38;
  // pto: %pto9
  uint64_t v39 = (uint64_t) v4;
  TASSIGN(v38, v39);
  TLOAD(v38, v37);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
  // pto: %pto10
  const int64_t v40 = 1;
  // pto: %pto10
  const int64_t v41 = 1;
  // pto: %pto10
  const int64_t v42 = 1;
  // pto: %pto10
  int64_t v43 = v7 * v9;
  // pto: %pto10
  int64_t v44 = v42 * v43;
  // pto: %pto10
  pto::Shape<1, 1, 1, -1, -1> v45 = pto::Shape<1, 1, 1, -1, -1>(v40, v41, v42, v7, v9);
  // pto: %pto10
  pto::Stride<-1, -1, -1, -1, -1> v46 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v44, v44, v43, v9, v7);
  // pto: %pto10
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v47 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v45, v46);
  // pto: %pto11
  __gm__ float* v48 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto11
  pto::Shape<1, 1, 1, 1, 4096> v49 = pto::Shape<1, 1, 1, 1, 4096>();
  // pto: %pto11
  pto::Stride<4096, 4096, 4096, 4096, 1> v50 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  // pto: %pto11
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v48, v49, v50);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
  TSTORE(v51, v38);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}