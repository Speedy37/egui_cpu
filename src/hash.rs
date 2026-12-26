/// Hashes the paint jobs into the keys of the cache: 64 bits, two values at once.
///
/// A job found by its hash isn't compared to the cached one, so each value must change the hash, by its place among
/// the others too.
pub struct Hash64(u64);

impl Hash64 {
    #[inline(always)]
    pub fn new() -> Self {
        Self(0x243f_6a88_85a3_08d3) // digits of pi
    }

    #[inline(always)]
    pub fn hash(&mut self, a: u32, b: u32) {
        self.hash_u64(u64::from(a) | (u64::from(b) << 32));
    }

    /// The halves of the 128 bits product xored together, as wyhash does: each bit of `v` and of the values before
    /// it reaches all of the hash.
    #[inline(always)]
    pub fn hash_u64(&mut self, v: u64) {
        let product = u128::from(self.0 ^ v) * 0x9e37_79b9_7f4a_7c15;
        self.0 = (product as u64) ^ ((product >> 64) as u64);
    }

    /// The hash of `v` after what gave the hash `state`
    #[inline(always)]
    pub fn resume(state: u64, v: u64) -> u64 {
        let mut hasher = Self(state);
        hasher.hash_u64(v);
        hasher.finalize()
    }

    #[inline(always)]
    pub fn finalize(&self) -> u64 {
        self.0
    }
}
