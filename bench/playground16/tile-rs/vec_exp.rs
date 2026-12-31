// Element-wise exp over 512 f32. One of the five teaching primitives.
#![feature(no_core)]
#![no_std]
#![no_core]

extern crate tile_std;use tile_std::tile::{__tile_exp_f32, __tile_load_f32, __tile_store_f32, GmView, GmViewMut};

#[tile_std::tile_kernel]
pub fn vec_exp(a: GmView<1, 512, f32>, out: GmViewMut<1, 512, f32>) {
    unsafe {
        let at = __tile_load_f32(a.as_ptr(), 1, 512);
        let e = __tile_exp_f32(0, at, 1, 512);
        __tile_store_f32(out.as_mut_ptr(), e, 1, 512);
    }
}
