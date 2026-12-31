// Hand-transcribed from router_topk_glm53_1x288_k8.tile (the tile-rs IR the
// generator writes); it mirrors the .tile's three calls exactly.
#![feature(no_core)]
#![no_std]
#![no_core]
#![allow(unused_unsafe, unused_variables, non_snake_case)]
use tile_std::tile::*;

#[no_mangle]
pub unsafe extern "C" fn glm53_router_288_8(a0: *mut f32, a1: *mut f32, a2: *mut u32) {
    let v = tile_load_f32::<1, 288>(a0);
    let o = tile_topk_f32::<1, 288, 8>(v, a2);
    tile_store_f32::<1, 8>(a1, o);
}
