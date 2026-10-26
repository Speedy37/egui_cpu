//! Benchmarks of the `unorm_mult` and blend kernels of `color/research.rs`, behind the tables of the `color` docs.
//!
//! `cargo bench --features research --bench research`
//!
//! Each kernel runs over buffers of [`PIXELS`] pixels that fit in L1 with their output, so the numbers are the
//! compute throughput, comparable with the llvm-mca pixels per cycle of the tables.

use criterion::{
    BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main, measurement::WallTime,
};
use egui_software_backend::research;
use std::hint::black_box;

/// 8 KiB per buffer
const PIXELS: usize = 2048;

/// Premultiplied pseudo random pixels, with the alpha special cases mixed in
fn pseudo_random_pixels(seed: &mut u32, n: usize) -> Vec<[u8; 4]> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            let mut px = seed.to_le_bytes();
            px[3] = match px[0] % 8 {
                0 => 0,
                1 => 255,
                _ => px[3],
            };
            px.map(|c| c.min(px[3]))
        })
        .collect()
}

struct Buffers {
    a: Vec<[u8; 4]>,
    b: Vec<[u8; 4]>,
    out: Vec<[u8; 4]>,
}

impl Buffers {
    fn new() -> Self {
        let mut seed = 0x1234_5678;
        Self {
            a: pseudo_random_pixels(&mut seed, PIXELS),
            b: pseudo_random_pixels(&mut seed, PIXELS),
            out: vec![[0; 4]; PIXELS],
        }
    }

    /// Benches a `_slice` loop of `research`, `a` and `b` being the src and dst of the blends
    fn bench(
        &mut self,
        group: &mut BenchmarkGroup<'_, WallTime>,
        name: &str,
        slice: impl Fn(&[u8], &[u8], &mut [u8]),
    ) {
        group.bench_function(name, |bencher| {
            bencher.iter(|| {
                slice(
                    black_box(self.a.as_flattened()),
                    black_box(self.b.as_flattened()),
                    black_box(self.out.as_flattened_mut()),
                )
            })
        });
    }

    /// Benches the crate's blend, in place on `out`: blending the same dst again doesn't change the work it does
    fn bench_in_place(
        &mut self,
        group: &mut BenchmarkGroup<'_, WallTime>,
        name: &str,
        blend: impl Fn(&[[u8; 4]], &mut [[u8; 4]]),
    ) {
        self.out.copy_from_slice(&self.b);
        group.bench_function(name, |bencher| {
            bencher.iter(|| blend(black_box(&self.a), black_box(&mut self.out)))
        });
    }
}

fn unorm_mult(c: &mut Criterion) {
    let mut group = c.benchmark_group("unorm_mult");
    group.throughput(Throughput::Elements(PIXELS as u64));
    let mut buffers = Buffers::new();
    let level = fearless_simd::Level::new();

    #[cfg(target_arch = "x86_64")]
    {
        use research::x86::*;
        if let Some(simd) = level.as_sse4_2() {
            buffers.bench(&mut group, "sse/full/shift_add", |a, b, out| {
                sse_full_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/full/mulhi", |a, b, out| {
                sse_full_mulhi_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/half/shift_add", |a, b, out| {
                sse_half_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/half/mulhi", |a, b, out| {
                sse_half_mulhi_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/main", |a, b, out| {
                sse_unorm_mult_main_slice(simd, a, b, out)
            });
        }
        if let Some(simd) = level.as_avx2() {
            buffers.bench(&mut group, "avx2/full/shift_add", |a, b, out| {
                avx2_full_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx2/full/mulhi", |a, b, out| {
                avx2_full_mulhi_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx2/half/shift_add", |a, b, out| {
                avx2_half_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx2/half/mulhi", |a, b, out| {
                avx2_half_mulhi_slice(simd, a, b, out)
            });
        }
        if let Some(simd) = level.as_avx512() {
            buffers.bench(&mut group, "avx512/full/shift_add", |a, b, out| {
                avx512_full_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx512/full/mulhi", |a, b, out| {
                avx512_full_mulhi_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx512/half/shift_add", |a, b, out| {
                avx512_half_shift_add_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx512/half/mulhi", |a, b, out| {
                avx512_half_mulhi_slice(simd, a, b, out)
            });
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon() {
        use research::neon::*;
        buffers.bench(&mut group, "neon/shift_add", |a, b, out| {
            neon_shift_add_slice(simd, a, b, out)
        });
        buffers.bench(&mut group, "neon/mulhi", |a, b, out| {
            neon_mulhi_slice(simd, a, b, out)
        });
        buffers.bench(&mut group, "neon/main", |a, b, out| {
            neon_unorm_mult_main_slice(simd, a, b, out)
        });
    }
    group.finish();
}

fn blend(c: &mut Criterion) {
    let mut group = c.benchmark_group("blend");
    group.throughput(Throughput::Elements(PIXELS as u64));
    let mut buffers = Buffers::new();
    let level = fearless_simd::Level::new();

    #[cfg(target_arch = "x86_64")]
    {
        use research::x86::*;
        if let Some(simd) = level.as_sse4_2() {
            buffers.bench_in_place(&mut group, "sse/crate", |src, dst| {
                research::crate_blend(simd, src, dst)
            });
            buffers.bench(&mut group, "sse/full", |a, b, out| {
                sse_blend_full_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/half", |a, b, out| {
                sse_blend_half_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "sse/main", |a, b, out| {
                sse_blend_main_slice(simd, a, b, out)
            });
        }
        if let Some(simd) = level.as_avx2() {
            buffers.bench_in_place(&mut group, "avx2/crate", |src, dst| {
                research::crate_blend(simd, src, dst)
            });
            buffers.bench(&mut group, "avx2/full", |a, b, out| {
                avx2_blend_full_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx2/half", |a, b, out| {
                avx2_blend_half_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx2/main", |a, b, out| {
                avx2_blend_main_slice(simd, a, b, out)
            });
        }
        if let Some(simd) = level.as_avx512() {
            buffers.bench_in_place(&mut group, "avx512/crate", |src, dst| {
                research::crate_blend(simd, src, dst)
            });
            buffers.bench(&mut group, "avx512/full", |a, b, out| {
                avx512_blend_full_slice(simd, a, b, out)
            });
            buffers.bench(&mut group, "avx512/half", |a, b, out| {
                avx512_blend_half_slice(simd, a, b, out)
            });
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon() {
        buffers.bench_in_place(&mut group, "neon/crate", |src, dst| {
            research::crate_blend(simd, src, dst)
        });
        buffers.bench(&mut group, "neon/main", |a, b, out| {
            research::neon::neon_blend_main_slice(simd, a, b, out)
        });
    }
    group.finish();
}

criterion_group!(benches, unorm_mult, blend);
criterion_main!(benches);
