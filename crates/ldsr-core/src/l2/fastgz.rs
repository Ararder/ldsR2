//! Minimal, fast Huffman-only DEFLATE / gzip member encoder.
//!
//! LD score text is ~3.5 bits/byte of order-0 entropy and has little long-range redundancy, so a
//! single dynamic-Huffman block of literals gives the same size as zlib level 1 (2.26x on chr21
//! stratified output) at several times the speed. Output is a standard RFC 1952 gzip member
//! (RFC 1951 BTYPE=10 block, literals only + end-of-block), readable by any gzip implementation.

const MAX_BITS: usize = 15;

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { out: Vec::with_capacity(cap), acc: 0, bits: 0 }
    }

    #[inline(always)]
    fn put(&mut self, code: u64, len: u32) {
        self.acc |= code << self.bits;
        self.bits += len;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.out
    }
}

/// Huffman code lengths (<= max_bits) for `freq`; zero-frequency symbols get length 0.
fn code_lengths(freq: &[u64], max_bits: usize) -> Vec<u8> {
    let n = freq.len();
    let mut f: Vec<u64> = freq.to_vec();
    loop {
        let syms: Vec<usize> = (0..n).filter(|&i| f[i] > 0).collect();
        let mut lens = vec![0u8; n];
        if syms.is_empty() {
            return lens;
        }
        if syms.len() == 1 {
            lens[syms[0]] = 1;
            return lens;
        }
        // Standard Huffman via two-queue merge on sorted leaves.
        let mut leaves: Vec<(u64, usize)> = syms.iter().map(|&i| (f[i], i)).collect();
        leaves.sort();
        let m = leaves.len();
        // nodes: weight, parent
        let mut weight: Vec<u64> = leaves.iter().map(|l| l.0).collect();
        let mut parent: Vec<usize> = vec![usize::MAX; 2 * m - 1];
        weight.resize(2 * m - 1, 0);
        let (mut li, mut ni) = (0usize, m);
        let mut next = m;
        let pick = |li: &mut usize, ni: &mut usize, next: usize, weight: &Vec<u64>| -> usize {
            if *li < m && (*ni >= next || weight[*li] <= weight[*ni]) {
                *li += 1;
                *li - 1
            } else {
                *ni += 1;
                *ni - 1
            }
        };
        while next < 2 * m - 1 {
            let a = pick(&mut li, &mut ni, next, &weight);
            let b = pick(&mut li, &mut ni, next, &weight);
            weight[next] = weight[a] + weight[b];
            parent[a] = next;
            parent[b] = next;
            next += 1;
        }
        let mut depth = vec![0usize; 2 * m - 1];
        let mut max_d = 0;
        for k in (0..2 * m - 2).rev() {
            depth[k] = depth[parent[k]] + 1;
        }
        for (k, &(_, sym)) in leaves.iter().enumerate() {
            lens[sym] = depth[k] as u8;
            max_d = max_d.max(depth[k]);
        }
        if max_d <= max_bits {
            return lens;
        }
        // Flatten the distribution and retry (rare; only with extremely skewed frequencies).
        for v in f.iter_mut() {
            if *v > 0 {
                *v = (*v >> 1) | 1;
            }
        }
    }
}

/// Canonical codes (bit-reversed for LSB-first emission) from code lengths.
fn canonical_codes(lens: &[u8]) -> Vec<u16> {
    let mut bl_count = [0u16; MAX_BITS + 1];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u16; MAX_BITS + 2];
    let mut code = 0u16;
    for bits in 1..=MAX_BITS {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u16; lens.len()];
    for (s, &l) in lens.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            codes[s] = (c.reverse_bits()) >> (16 - l as u32);
        }
    }
    codes
}

/// Encode `data` as one gzip member (Huffman-only dynamic block).
pub fn gzip_member(data: &[u8]) -> Vec<u8> {
    // Literal/length frequencies (4 interleaved tables for ILP).
    let mut f4 = [[0u64; 256]; 4];
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        f4[0][c[0] as usize] += 1;
        f4[1][c[1] as usize] += 1;
        f4[2][c[2] as usize] += 1;
        f4[3][c[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        f4[0][b as usize] += 1;
    }
    let mut freq = vec![0u64; 257];
    for s in 0..256 {
        freq[s] = f4[0][s] + f4[1][s] + f4[2][s] + f4[3][s];
    }
    freq[256] = 1; // end of block
    let ll_lens = code_lengths(&freq, MAX_BITS);
    let ll_codes = canonical_codes(&ll_lens);

    // Code-length alphabet: lengths of 257 lit/len codes + 1 distance code (length 0), no RLE.
    let hlit = 257usize;
    let mut all_lens: Vec<u8> = ll_lens.clone();
    all_lens.push(0); // single distance code, zero bits (no distances used)
    let mut cl_freq = vec![0u64; 19];
    for &l in &all_lens {
        cl_freq[l as usize] += 1;
    }
    let cl_lens = code_lengths(&cl_freq, 7);
    let cl_codes = canonical_codes(&cl_lens);
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let mut hclen = 19;
    while hclen > 4 && cl_lens[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }

    let mut w = BitWriter::with_capacity(data.len() / 2 + 1024);
    // gzip header: ID1 ID2 CM FLG MTIME(4) XFL OS
    w.out.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255]);
    w.put(1, 1); // BFINAL
    w.put(2, 2); // BTYPE = 10 (dynamic)
    w.put((hlit - 257) as u64, 5);
    w.put(0, 5); // HDIST = 1 code
    w.put((hclen - 4) as u64, 4);
    for &sym in CL_ORDER.iter().take(hclen) {
        w.put(cl_lens[sym] as u64, 3);
    }
    for &l in &all_lens {
        w.put(cl_codes[l as usize] as u64, cl_lens[l as usize] as u32);
    }

    // Literals: fused (code | len << 16) table.
    let mut table = [0u32; 256];
    for s in 0..256 {
        table[s] = (ll_codes[s] as u32) | ((ll_lens[s] as u32) << 16);
    }
    // Emit up to 4 literals (<= 60 bits) per accumulator update.
    let mut it = data.chunks_exact(4);
    for c in &mut it {
        let e0 = table[c[0] as usize];
        let e1 = table[c[1] as usize];
        let e2 = table[c[2] as usize];
        let e3 = table[c[3] as usize];
        let (l0, l1, l2, l3) = (e0 >> 16, e1 >> 16, e2 >> 16, e3 >> 16);
        let code = (e0 & 0xFFFF) as u64
            | (((e1 & 0xFFFF) as u64) << l0)
            | (((e2 & 0xFFFF) as u64) << (l0 + l1))
            | (((e3 & 0xFFFF) as u64) << (l0 + l1 + l2));
        let len = l0 + l1 + l2 + l3;
        if len <= 32 {
            w.put(code, len);
        } else {
            w.put(code & ((1u64 << 30) - 1), 30);
            w.put(code >> 30, len - 30);
        }
    }
    for &b in it.remainder() {
        let e = table[b as usize];
        w.put((e & 0xFFFF) as u64, e >> 16);
    }
    w.put(ll_codes[256] as u64, ll_lens[256] as u32);
    let mut out = w.finish();
    let crc = {
        let mut h = crc32fast::Hasher::new();
        h.update(data);
        h.finalize()
    };
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn roundtrip_with_flate2() {
        let mut text = Vec::new();
        for i in 0..20000u32 {
            text.extend_from_slice(format!("21\trs{}\t{}\t{:.3}\t-0.000\n", i * 7, 9411239 + i, (i as f64) * 0.37).as_bytes());
        }
        text.push(0xFF); // a rare byte
        for data in [&text[..], &b""[..], &b"a"[..], &b"aaaa"[..]] {
            let gz = gzip_member(data);
            let mut d = flate2::read::MultiGzDecoder::new(&gz[..]);
            let mut out = Vec::new();
            d.read_to_end(&mut out).unwrap();
            assert_eq!(out, data);
        }
    }
}
