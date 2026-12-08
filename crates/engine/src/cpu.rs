//! The vector instructions the engine's kernels use, as the running CPU has them (checked once): AVX-512 (F, BW, VNNI
//! with AVX2 and FMA), AVX-VNNI (AVX2, FMA and the 256-bit VNNI of Intel's cores from the 12th generation), AVX2
//! (with FMA: Intel from Haswell, every AMD Zen), AVX (Intel's Sandy and Ivy Bridge: 256-bit floats, 128-bit
//! integers with SSSE3 and SSE4.1, no FMA), or none of them (the plain paths, correct and slow): AVX-512 is not
//! every CPU's, so every level down to AVX has its kernels. On aarch64, ARMv8.2's dot products (`dotprod`).

use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    Plain,
    Avx,
    Avx2,
    AvxVnni,
    Avx512,
}

/// The kernels' level: the CPU's.
pub fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let cap = match std::env::var("SETSUNA_BENCH_LEVEL").as_deref() {
            Ok("avx-vnni") => Level::AvxVnni,
            Ok("avx2") => Level::Avx2,
            Ok("avx") => Level::Avx,
            Ok("plain") => Level::Plain,
            _ => Level::Avx512,
        };
        detected().min(cap)
    })
}

/// AVX-512 F, BW, VNNI (with AVX2 and FMA).
pub fn avx512() -> bool {
    level() == Level::Avx512
}

/// AVX2 and FMA (every level from `Avx2` up).
pub fn avx2() -> bool {
    level() >= Level::Avx2
}

/// AVX with SSSE3 and SSE4.1 (every level from `Avx` up).
pub fn avx() -> bool {
    level() >= Level::Avx
}

/// ARMv8.2's dot products (SDOT / UDOT: aarch64 phones since about 2018).
pub fn dotprod() -> bool {
    static DOT: OnceLock<bool> = OnceLock::new();
    *DOT.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("dotprod")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    })
}

/// The CPU has AVX-VNNI (with AVX2 and FMA), whatever level it is at.
pub fn has_avx_vnni() -> bool {
    static VNNI: OnceLock<bool> = OnceLock::new();
    *VNNI.get_or_init(avx_vnni_present)
}

fn detected() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        let f = |name: &str| match name {
            "avx512f" => is_x86_feature_detected!("avx512f"),
            "avx512bw" => is_x86_feature_detected!("avx512bw"),
            "avx512vnni" => is_x86_feature_detected!("avx512vnni"),
            "avx2" => is_x86_feature_detected!("avx2"),
            "fma" => is_x86_feature_detected!("fma"),
            "avx" => is_x86_feature_detected!("avx"),
            "ssse3" => is_x86_feature_detected!("ssse3"),
            "sse4.1" => is_x86_feature_detected!("sse4.1"),
            _ => false,
        };
        let avx = f("avx") && f("ssse3") && f("sse4.1");
        let avx2 = avx && f("avx2") && f("fma");
        if avx2 && f("avx512f") && f("avx512bw") && f("avx512vnni") {
            return Level::Avx512;
        }
        if avx2 && avx_vnni_present() {
            return Level::AvxVnni;
        }
        if avx2 {
            return Level::Avx2;
        }
        if avx {
            return Level::Avx;
        }
    }
    Level::Plain
}

fn avx_vnni_present() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avxvnni")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
