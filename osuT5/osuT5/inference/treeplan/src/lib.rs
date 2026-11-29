//! Native guess planner for the speculative tree decoder.
//!
//! This is a line-by-line port of `mlx_decode._Speculator` (the statistics, the candidate
//! lists and the best-first tree) plus the host side of a CUDA round from
//! `tree_decode._generate_tree` (walking the tree, committing rows, filling the pinned
//! buffers). It must produce exactly what the Python code produces: the same plans, bit for
//! bit, because in fp16 the shape of a round nudges the last bits of the logits.
//!
//! Where the Python code keeps memo tables, this version keeps every count table sorted by
//! (count, insertion order), so the few best entries are read off directly.
//!
//! The C ABI is used through ctypes; there are no dependencies.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

const GAP: i64 = 1 << 20;
const KIND_ORDERS: [usize; 5] = [8, 6, 4, 2, 1];
const VALUE_HISTORY: usize = 3;
const TIME_UNITS: i64 = 24;

// Sorts of echo (see `Speculator::read_echo`), by what was wrong in the prefix of the row that
// drew it: its own token, one token further up with the same tokens since, or anything else as
// long as its own token is the same. The priors are the share that is right before any has
// been scored.
const ECHO_OWN_WRONG: u8 = 0;
const ECHO_EXACT: u8 = 1;
const ECHO_LOOSE: u8 = 2;
const ECHO_PRIOR: [f64; 3] = [0.5, 0.8, 0.5];
const ECHO_PRIOR_WEIGHT: f64 = 4.0;
const TIME_UNITS_F: f64 = 24.0;

// ---------------------------------------------------------------- a small fast hasher
#[derive(Default)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64)
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u64)
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64)
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64)
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

// ---------------------------------------------------------------- tiny fixed-capacity stack vec
struct StackVec<T: Copy, const N: usize> {
    buf: [T; N],
    len: usize,
}
impl<T: Copy, const N: usize> StackVec<T, N> {
    #[inline]
    fn new(init: T) -> Self {
        StackVec {
            buf: [init; N],
            len: 0,
        }
    }
    #[inline]
    fn push(&mut self, v: T) {
        self.buf[self.len] = v;
        self.len += 1;
    }
    #[inline]
    fn as_slice(&self) -> &[T] {
        &self.buf[..self.len]
    }
}

// ---------------------------------------------------------------- beat-grid helpers
fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn time_to_beat_pos(beats: &[i64], tv: i64) -> Option<f64> {
    let n = beats.len();
    if n < 2 {
        return None;
    }
    let pp = beats.partition_point(|&b| b <= tv);
    if pp == 0 {
        let bl = beats[1] - beats[0];
        return if bl > 0 {
            Some((tv - beats[0]) as f64 / bl as f64)
        } else {
            None
        };
    }
    let bi = pp - 1;
    if bi >= n - 1 {
        let bl = beats[n - 1] - beats[n - 2];
        return if bl > 0 {
            Some((n - 1) as f64 + (tv - beats[n - 1]) as f64 / bl as f64)
        } else {
            None
        };
    }
    let bl = beats[bi + 1] - beats[bi];
    if bl > 0 {
        Some(bi as f64 + (tv - beats[bi]) as f64 / bl as f64)
    } else {
        None
    }
}

fn beat_pos_to_time(beats: &[i64], bpos: f64) -> Option<i64> {
    let n = beats.len();
    if n < 2 {
        return None;
    }
    let bi = (bpos + 1e-6).floor() as i64;
    let mut frac = bpos - bi as f64;
    if frac < 1e-5 {
        frac = 0.0;
    }
    if bi < 0 {
        let bl = beats[1] - beats[0];
        return Some((beats[0] as f64 + bpos * bl as f64 + 0.35).floor() as i64);
    }
    if bi >= (n - 1) as i64 {
        let bl = beats[n - 1] - beats[n - 2];
        return Some(
            (beats[n - 1] as f64 + (bpos - (n - 1) as f64) * bl as f64 + 0.35).floor() as i64,
        );
    }
    let biu = bi as usize;
    let bl = beats[biu + 1] - beats[biu];
    Some((beats[biu] as f64 + frac * bl as f64 + 0.35).floor() as i64)
}

fn quantize_snap_frac(bpos: f64, bl: f64) -> (i64, f64) {
    const DIVS: [i64; 7] = [2, 4, 3, 6, 8, 12, 16];
    let bi = (bpos + 1e-6).floor() as i64;
    let frac = bpos - bi as f64;
    let tol = 1.05 / if bl > 1.0 { bl } else { 1.0 };
    if frac <= tol {
        return (1, bi as f64);
    }
    if 1.0 - frac <= tol {
        return (1, (bi + 1) as f64);
    }
    let mut best: Option<(f64, i64, f64)> = None;
    for (rank, &d) in DIVS.iter().enumerate() {
        let k = (frac * d as f64 + 0.5).floor() as i64;
        if k > 0 && k < d {
            let err = (frac - k as f64 / d as f64).abs();
            if err <= tol {
                let score = err * bl + 0.08 * rank as f64;
                if best.map_or(true, |b| score < b.0) {
                    let g = gcd(k, d);
                    best = Some((score, d / g, bi as f64 + k as f64 / d as f64));
                }
            }
        }
    }
    if let Some((_, div, sb)) = best {
        (div, sb)
    } else {
        (0, bpos)
    }
}

// ---------------------------------------------------------------- count tables
/// What the Python code keeps as `[{sym: count}, total]`: the dict's insertion order is the
/// index order here, and `order` lists the indices by (count descending, index ascending).
#[derive(Default)]
struct Entry {
    syms: Vec<i64>,
    counts: Vec<u32>,
    order: Vec<u32>,
    rank: Vec<u32>,
    index: Option<Map<i64, u32>>,
    total: u64,
}

impl Entry {
    #[inline]
    fn find(&self, sym: i64) -> Option<usize> {
        match &self.index {
            Some(m) => m.get(&sym).map(|&i| i as usize),
            None => self.syms.iter().position(|&s| s == sym),
        }
    }

    fn add(&mut self, sym: i64) {
        self.total += 1;
        match self.find(sym) {
            None => {
                let i = self.syms.len() as u32;
                self.syms.push(sym);
                self.counts.push(1);
                self.rank.push(self.order.len() as u32);
                self.order.push(i);
                if let Some(m) = &mut self.index {
                    m.insert(sym, i);
                } else if self.syms.len() > 12 {
                    self.index = Some(
                        self.syms
                            .iter()
                            .enumerate()
                            .map(|(j, &s)| (s, j as u32))
                            .collect(),
                    );
                }
            }
            Some(i) => {
                self.counts[i] += 1;
                let c = self.counts[i];
                let mut p = self.rank[i] as usize;
                while p > 0 {
                    let q = self.order[p - 1] as usize;
                    if self.counts[q] < c || (self.counts[q] == c && q > i) {
                        self.order[p] = q as u32;
                        self.rank[q] = p as u32;
                        p -= 1;
                    } else {
                        break;
                    }
                }
                self.order[p] = i as u32;
                self.rank[i] = p as u32;
            }
        }
    }
}

/// `_blend` followed by `_top(.., k)`: longest context first, a shorter context only fills in
/// what the longer ones have not seen; the k most probable, ties in insertion order.
fn blend_top_into(entries: &[Option<&Entry>], limit: f64, k: usize, cands: &mut Vec<(i64, f64)>) {
    cands.clear();
    let mut w = 1.0f64;
    let mut seen: [Option<&Entry>; 16] = [None; 16];
    let mut n_seen = 0usize;
    for e in entries.iter().flatten() {
        let tot = (e.total + 1) as f64;
        let mut taken = 0;
        for &idx in &e.order {
            let sym = e.syms[idx as usize];
            if seen[..n_seen]
                .iter()
                .any(|s| s.unwrap().find(sym).is_some())
            {
                continue;
            }
            cands.push((sym, w * (e.counts[idx as usize] as f64) / tot));
            taken += 1;
            if taken == k {
                break;
            }
        }
        if n_seen < 16 {
            seen[n_seen] = Some(e);
            n_seen += 1;
        }
        w /= tot;
        if w < limit {
            break;
        }
    }
    if cands.len() > 1 {
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)); // stable
        cands.truncate(k);
    }
}

#[inline]
fn out_add(out: &mut Vec<(i64, f64)>, tok: i64, val: f64) {
    match out.iter_mut().find(|e| e.0 == tok) {
        Some(e) => e.1 += val,
        None => out.push((tok, 0.0 + val)),
    }
}

#[inline]
fn out_max(out: &mut Vec<(i64, f64)>, tok: i64, val: f64) {
    match out.iter_mut().find(|e| e.0 == tok) {
        Some(e) => {
            if val > e.1 {
                e.1 = val;
            }
        }
        None => out.push((tok, if val > 0.0 { val } else { 0.0 })),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct KindKey {
    n: u8,
    k: [i32; 8],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct ValueKey {
    kind: i32,
    n: u8,
    own: [i64; 3],
    gap_tag: u8, // 0: key without a gap, 1: gap is None, 2: gap is a number
    gap: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct BdKey {
    n: u8,
    bd: [i64; 3],
    ph: i32,
    obj_k: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct HsKey {
    n: u8,
    hs: [i64; 3],
    db: i64,
    ph: i32,
}

#[derive(Clone, Copy, Default)]
struct Recent {
    n: u8,
    v: [i64; 3],
}

#[derive(Clone, Copy)]
struct StateHead {
    kinds: [i32; 8],
    nk: u8,
    last_time: Option<i64>,
    gap: Option<i64>,
    prev_tok: i64,
    pos_hist: [i64; 8],
    np: u8,
    last_sb: Option<f64>,
    bdelta_hist: [i64; 3],
    nbd: u8,
    last_obj_k: i32,
}

impl StateHead {
    fn empty() -> Self {
        StateHead {
            kinds: [0; 8],
            nk: 0,
            last_time: None,
            gap: None,
            prev_tok: -1,
            pos_hist: [0; 8],
            np: 0,
            last_sb: None,
            bdelta_hist: [0; 3],
            nbd: 0,
            last_obj_k: -1,
        }
    }
}

#[derive(Default)]
struct PlanScratch {
    prob: Vec<f64>,
    heads: Vec<StateHead>,
    vals_arena: Vec<Recent>, // contiguous n_kinds slices per state in plan()
    list_items: Vec<(i64, f64)>,
    list_ranges: Vec<(usize, usize)>,
    heap: BinaryHeap<HeapItem>,
    likely: Vec<(i64, f64)>,
    tmp_blend: Vec<(i64, f64)>,
    out_buf: Vec<(i64, f64)>,
    echo_buf: Vec<(i64, f64)>,
    echo: Echo,
    /// Per row of the plan: the old row whose draw is echoed below it (or -1) and the sort of echo.
    src: Vec<(i64, u8)>,
    /// Per row of the plan: the sort and token of the echo its children were offered.
    used: Vec<Option<(u8, i64)>>,
}

/// The tree of the previous plan and the echo each of its rows offered to its children.
#[derive(Default)]
struct LastPlan {
    live: bool,
    toks: Vec<i64>,
    parent: Vec<i64>,
    depth: Vec<i64>,
    used: Vec<Option<(u8, i64)>>,
}

/// The rows of the previous round as the next plan reads them.
#[derive(Default)]
struct Echo {
    live: bool,
    /// Depth of each old row below the new known token.
    below: Vec<i64>,
    /// Dead rows that drew a token and reach past the row the round ended on.
    usable: Vec<bool>,
    /// The first wrong child of the row the round ended on, or -1.
    wrong: i64,
}

pub struct Speculator {
    kind_of: Vec<i32>,
    ts_lo: i64,
    ts_hi: i64,
    floor: f64,
    branch: usize,
    row_sizes: Vec<i64>,
    time_kind: i32,
    n_kinds: usize,
    // Domain feature token ranges & kinds (-1 / -2 when absent)
    has_extra: bool,
    snap_lo: i64,
    snap_hi: i64,
    snap_kind: i32,
    pos_kind: i32,
    ref_kind: i32,
    hs_kind: i32,
    beat_lo: i64,
    beat_hi: i64,
    meas_lo: i64,
    meas_hi: i64,
    beats: Vec<i64>,
    // Statistics tables
    kinds: Map<KindKey, Entry>,
    values: Map<ValueKey, Entry>,
    bdeltas: Map<BdKey, Entry>,
    hs_bd: Map<HsKey, Entry>,
    pos_to_ref: Map<i64, Entry>,
    pos_last_ref: Map<i64, i64>,
    pos_lag_ctx: Map<i32, Entry>,
    head: StateHead,
    vals: Vec<Recent>,
    windows: u64,
    scratch: PlanScratch,
    last: LastPlan,
    /// (sort, kind of the echoed token) -> [hits, tries]
    echo_hits: Map<(u8, i32), [u32; 2]>,
}

struct HeapItem {
    neg_p: f64,
    tie: u64,
    par: usize,
    cl: usize,
    ci: usize,
}
impl PartialEq for HeapItem {
    fn eq(&self, o: &Self) -> bool {
        self.neg_p == o.neg_p && self.tie == o.tie
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapItem {
    // BinaryHeap is a max-heap; heapq pops the smallest (neg_p, tie).
    fn cmp(&self, o: &Self) -> Ordering {
        o.neg_p
            .partial_cmp(&self.neg_p)
            .unwrap_or(Ordering::Equal)
            .then(o.tie.cmp(&self.tie))
    }
}

impl Speculator {
    fn new(
        kind_of: Vec<i32>,
        ts_lo: i64,
        ts_hi: i64,
        floor: f64,
        branch: usize,
        row_sizes: Vec<i64>,
        extra_ranges: &[i64],
    ) -> Self {
        let time_kind = kind_of[ts_lo as usize];
        let n_kinds = (kind_of.iter().copied().max().unwrap_or(0).max(0) + 2) as usize;
        let get = |i: usize| {
            if i < extra_ranges.len() {
                extra_ranges[i]
            } else {
                -1
            }
        };
        let snap_lo = get(0);
        let snap_hi = get(1);
        let pos_lo = get(2);
        let ref_lo = get(4);
        let hs_lo = get(6);
        let beat_lo = get(8);
        let beat_hi = get(9);
        let meas_lo = get(10);
        let meas_hi = get(11);
        let kind_at = |lo: i64| -> i32 {
            if lo >= 0 && (lo as usize) < kind_of.len() {
                kind_of[lo as usize]
            } else {
                -2
            }
        };
        let snap_kind = kind_at(snap_lo);
        let pos_kind = kind_at(pos_lo);
        let ref_kind = kind_at(ref_lo);
        let hs_kind = kind_at(hs_lo);
        let has_extra = extra_ranges.iter().any(|&v| v >= 0);
        Speculator {
            kind_of,
            ts_lo,
            ts_hi,
            floor,
            branch,
            row_sizes,
            time_kind,
            n_kinds,
            has_extra,
            snap_lo,
            snap_hi,
            snap_kind,
            pos_kind,
            ref_kind,
            hs_kind,
            beat_lo,
            beat_hi,
            meas_lo,
            meas_hi,
            beats: Vec::new(),
            kinds: Map::default(),
            values: Map::default(),
            bdeltas: Map::default(),
            hs_bd: Map::default(),
            pos_to_ref: Map::default(),
            pos_last_ref: Map::default(),
            pos_lag_ctx: Map::default(),
            head: StateHead::empty(),
            vals: vec![Recent::default(); n_kinds],
            windows: 0,
            scratch: PlanScratch::default(),
            last: LastPlan::default(),
            echo_hits: Map::default(),
        }
    }

    #[inline]
    fn kind(&self, tok: i64) -> i32 {
        if tok >= 0 && (tok as usize) < self.kind_of.len() {
            self.kind_of[tok as usize]
        } else {
            -1
        }
    }

    fn snap_bpos(&self, tv: i64) -> Option<(i64, f64)> {
        if self.beats.len() < 2 {
            return None;
        }
        let bp = time_to_beat_pos(&self.beats, tv)?;
        let pp = self.beats.partition_point(|&b| b <= tv);
        let bi = if pp == 0 {
            0
        } else {
            (pp - 1).min(self.beats.len() - 2)
        };
        let bl = (self.beats[bi + 1] - self.beats[bi]) as f64;
        Some(quantize_snap_frac(bp, bl))
    }

    /// `_advance` in place -> (kind, symbol).
    fn advance_parts(&self, st: &mut StateHead, vals: &mut [Recent], tok: i64) -> (i32, i64) {
        let k = self.kind(tok);
        let sym = if k == self.time_kind {
            let s = match st.last_time {
                Some(l) => GAP + tok - l,
                None => -1,
            };
            st.last_time = Some(tok);
            st.gap = Some(s);
            if self.has_extra && self.beats.len() >= 2 {
                if let Some((_, sb)) = self.snap_bpos(tok - self.ts_lo) {
                    if let Some(prev_sb) = st.last_sb {
                        let db = ((sb - prev_sb) * TIME_UNITS_F + 0.5).floor() as i64;
                        if db >= 0 && db <= 16 * TIME_UNITS {
                            if (st.nbd as usize) < 3 {
                                st.bdelta_hist[st.nbd as usize] = db;
                                st.nbd += 1;
                            } else {
                                st.bdelta_hist = [st.bdelta_hist[1], st.bdelta_hist[2], db];
                            }
                        }
                    }
                    st.last_sb = Some(sb);
                }
            }
            s
        } else {
            tok
        };
        let r = &mut vals[(k + 1) as usize];
        if (r.n as usize) < VALUE_HISTORY {
            r.v[r.n as usize] = sym;
            r.n += 1;
        } else {
            r.v = [r.v[1], r.v[2], sym];
        }
        if (st.nk as usize) < 8 {
            st.kinds[st.nk as usize] = k;
            st.nk += 1;
        } else {
            st.kinds.copy_within(1..8, 0);
            st.kinds[7] = k;
        }
        st.prev_tok = tok;
        if self.has_extra {
            if k == self.pos_kind {
                if (st.np as usize) < 8 {
                    st.pos_hist[st.np as usize] = tok;
                    st.np += 1;
                } else {
                    st.pos_hist.copy_within(1..8, 0);
                    st.pos_hist[7] = tok;
                }
            }
            if k != self.time_kind
                && k != self.snap_kind
                && k != self.pos_kind
                && k != self.ref_kind
                && k != self.hs_kind
            {
                st.last_obj_k = k;
            }
        }
        (k, sym)
    }

    #[inline]
    fn kind_keys(st: &StateHead) -> StackVec<KindKey, 5> {
        let mut out = StackVec::new(KindKey::default());
        let n = st.nk as usize;
        for &o in &KIND_ORDERS {
            if n >= o {
                let mut k = [0i32; 8];
                k[..o].copy_from_slice(&st.kinds[n - o..n]);
                out.push(KindKey { n: o as u8, k });
            }
        }
        out
    }

    #[inline]
    fn value_keys(&self, k: i32, own: Recent, gap: Option<i64>) -> StackVec<ValueKey, 8> {
        let mut out = StackVec::new(ValueKey::default());
        let len = own.n as usize;
        for n in (0..=len).rev() {
            let mut v = [0i64; 3];
            v[..n].copy_from_slice(&own.v[len - n..len]);
            if k != self.time_kind {
                let (tag, g) = match gap {
                    Some(g) => (2u8, g),
                    None => (1u8, 0),
                };
                out.push(ValueKey {
                    kind: k,
                    n: n as u8,
                    own: v,
                    gap_tag: tag,
                    gap: g,
                });
            }
            out.push(ValueKey {
                kind: k,
                n: n as u8,
                own: v,
                gap_tag: 0,
                gap: 0,
            });
        }
        out
    }

    #[inline]
    fn bd_keys(
        bdh: &[i64; 3],
        nbd: u8,
        last_sb: Option<f64>,
        last_obj_k: i32,
    ) -> StackVec<BdKey, 12> {
        let mut out = StackVec::new(BdKey::default());
        let ph = match last_sb {
            Some(sb) => {
                let f = sb - (sb + 1e-6).floor();
                let p = (f * TIME_UNITS_F + 0.5).floor() as i64;
                p.rem_euclid(TIME_UNITS) as i32
            }
            None => -1,
        };
        let len = nbd as usize;
        for n in (0..=len).rev() {
            let mut v = [0i64; 3];
            v[..n].copy_from_slice(&bdh[len - n..len]);
            if ph >= 0 && last_obj_k >= 0 && n <= 2 {
                out.push(BdKey {
                    n: n as u8,
                    bd: v,
                    ph,
                    obj_k: last_obj_k,
                });
            }
            if ph >= 0 {
                out.push(BdKey {
                    n: n as u8,
                    bd: v,
                    ph,
                    obj_k: -1,
                });
            }
            out.push(BdKey {
                n: n as u8,
                bd: v,
                ph: -1,
                obj_k: -1,
            });
        }
        out
    }

    #[inline]
    fn hs_keys(own: Recent, bdh: &[i64; 3], nbd: u8, last_sb: Option<f64>) -> StackVec<HsKey, 12> {
        let mut out = StackVec::new(HsKey::default());
        let ph = match last_sb {
            Some(sb) => {
                let f = sb - (sb + 1e-6).floor();
                let p = (f * TIME_UNITS_F + 0.5).floor() as i64;
                p.rem_euclid(TIME_UNITS) as i32
            }
            None => -1,
        };
        let db = if nbd > 0 { bdh[(nbd - 1) as usize] } else { -1 };
        let len = own.n as usize;
        for n in (0..=len).rev() {
            let mut v = [0i64; 3];
            v[..n].copy_from_slice(&own.v[len - n..len]);
            if db >= 0 && ph >= 0 {
                out.push(HsKey {
                    n: n as u8,
                    hs: v,
                    db,
                    ph,
                });
            }
            if db >= 0 {
                out.push(HsKey {
                    n: n as u8,
                    hs: v,
                    db,
                    ph: -1,
                });
            }
            out.push(HsKey {
                n: n as u8,
                hs: v,
                db: -1,
                ph: -1,
            });
        }
        out
    }

    fn observe_inner(&mut self, tok: i64, learn_main: bool) {
        let k = self.kind(tok);
        let prev_tok = self.head.prev_tok;
        if learn_main {
            let kk = Self::kind_keys(&self.head);
            let own = self.vals[(k + 1) as usize];
            let gap = self.head.gap;
            let vk = self.value_keys(k, own, gap);
            let old_np = self.head.np;
            let old_ph = self.head.pos_hist;
            let old_sb = self.head.last_sb;
            let old_nbd = self.head.nbd;
            let old_bdh = self.head.bdelta_hist;
            let old_obj_k = self.head.last_obj_k;

            let mut head = self.head;
            let mut vals = std::mem::take(&mut self.vals);
            let (_, sym) = self.advance_parts(&mut head, &mut vals, tok);
            let new_sb = head.last_sb;
            self.head = head;
            self.vals = vals;

            for &key in kk.as_slice() {
                self.kinds.entry(key).or_default().add(k as i64);
            }
            for &key in vk.as_slice() {
                self.values.entry(key).or_default().add(sym);
            }
            if self.has_extra {
                if k == self.time_kind {
                    if let (Some(nsb), Some(osb)) = (new_sb, old_sb) {
                        let db = ((nsb - osb) * TIME_UNITS_F + 0.5).floor() as i64;
                        if db >= 0 && db <= 16 * TIME_UNITS {
                            let bdk = Self::bd_keys(&old_bdh, old_nbd, old_sb, old_obj_k);
                            for &key in bdk.as_slice() {
                                self.bdeltas.entry(key).or_default().add(db);
                            }
                        }
                    }
                }
                if k == self.hs_kind && self.beats.len() >= 2 {
                    let hsk = Self::hs_keys(own, &old_bdh, old_nbd, old_sb);
                    for &key in hsk.as_slice() {
                        self.hs_bd.entry(key).or_default().add(tok);
                    }
                }
                if k == self.pos_kind && old_np > 0 {
                    let mut lag_hit = 0i64;
                    let np = old_np as usize;
                    for lag in 1..=np {
                        if old_ph[np - lag] == tok {
                            lag_hit = lag as i64;
                            break;
                        }
                    }
                    self.pos_lag_ctx.entry(old_obj_k).or_default().add(lag_hit);
                    self.pos_lag_ctx.entry(-1).or_default().add(lag_hit);
                }
            }
        } else {
            let mut head = self.head;
            let mut vals = std::mem::take(&mut self.vals);
            self.advance_parts(&mut head, &mut vals, tok);
            self.head = head;
            self.vals = vals;
        }
        if self.has_extra && k == self.ref_kind && self.kind(prev_tok) == self.pos_kind {
            self.pos_to_ref.entry(prev_tok).or_default().add(tok);
            self.pos_last_ref.insert(prev_tok, tok);
        }
    }

    fn observe(&mut self, tok: i64) {
        self.observe_inner(tok, true);
    }

    fn start_window(&mut self, prompt: &[i64]) {
        self.beats.clear();
        if self.has_extra && (self.beat_lo >= 0 || self.meas_lo >= 0) && prompt.len() >= 2 {
            for i in 0..(prompt.len() - 1) {
                let t = prompt[i];
                let nxt = prompt[i + 1];
                if self.ts_lo <= t && t < self.ts_hi {
                    let is_beat = self.beat_lo >= 0 && self.beat_lo <= nxt && nxt < self.beat_hi;
                    let is_meas = self.meas_lo >= 0 && self.meas_lo <= nxt && nxt < self.meas_hi;
                    if is_beat || is_meas {
                        self.beats.push(t - self.ts_lo);
                    }
                }
            }
            if !self.beats.is_empty() {
                self.beats.sort_unstable();
                self.beats.dedup();
            }
        }
        let learn = self.windows == 0;
        self.windows += 1;
        self.head = StateHead::empty();
        self.vals.fill(Recent::default());
        self.last.live = false;
        for &t in prompt {
            self.observe_inner(t, learn);
        }
    }

    #[inline]
    fn value_list_into(
        &self,
        k: i32,
        st: &StateHead,
        vals: &[Recent],
        limit: f64,
        buf: &mut Vec<(i64, f64)>,
    ) {
        let keys = self.value_keys(k, vals[(k + 1) as usize], st.gap);
        let mut entries: [Option<&Entry>; 8] = [None; 8];
        for (i, key) in keys.as_slice().iter().enumerate() {
            entries[i] = self.values.get(key);
        }
        blend_top_into(&entries[..keys.len], limit, self.branch, buf);
    }

    #[inline]
    fn sym_token(&self, st: &StateHead, sym: i64) -> Option<i64> {
        if sym >= GAP / 2 {
            let last = st.last_time?;
            let tok = last + sym - GAP;
            if self.ts_lo <= tok && tok < self.ts_hi {
                Some(tok)
            } else {
                None
            }
        } else if sym < 0 {
            None
        } else {
            Some(sym)
        }
    }

    /// `_candidates`: likely next tokens from `(st, vals)` written into `out_buf`.
    fn candidates_into(
        &self,
        st: &StateHead,
        vals: &[Recent],
        likely: &mut Vec<(i64, f64)>,
        tmp: &mut Vec<(i64, f64)>,
        out: &mut Vec<(i64, f64)>,
    ) {
        out.clear();
        let limit = self.floor * 0.5;
        let keys = Self::kind_keys(st);
        let mut entries: [Option<&Entry>; 5] = [None; 5];
        for (i, key) in keys.as_slice().iter().enumerate() {
            entries[i] = self.kinds.get(key);
        }
        blend_top_into(&entries[..keys.len], limit, 2, likely);
        likely.retain(|kv| kv.1 >= self.floor);
        if !self.has_extra && likely.len() == 1 {
            let (k, pk) = (likely[0].0 as i32, likely[0].1);
            self.value_list_into(k, st, vals, limit, tmp);
            for &(sym, pv) in tmp.iter() {
                if let Some(tok) = self.sym_token(st, sym) {
                    out.push((tok, pk * pv));
                }
            }
            out.truncate(self.branch);
            return;
        }
        for i_k in 0..likely.len() {
            let (k64, pk) = likely[i_k];
            let k = k64 as i32;
            if self.has_extra {
                // 1. Beat-grid SNAPPING
                if k == self.snap_kind && self.beats.len() >= 2 {
                    if let Some(lt) = st.last_time {
                        if let Some((div, _)) = self.snap_bpos(lt - self.ts_lo) {
                            if div > 0 {
                                let sg = self.snap_lo + div;
                                if self.snap_lo <= sg && sg < self.snap_hi {
                                    out_max(out, sg, pk * 0.94);
                                    self.value_list_into(k, st, vals, limit, tmp);
                                    for &(sym, pv) in tmp.iter() {
                                        if let Some(tok) = self.sym_token(st, sym) {
                                            if tok != sg {
                                                out_max(out, tok, pk * pv * 0.25);
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }
                // 2. Beat-subdivision TIME_SHIFT
                if k == self.time_kind && self.beats.len() >= 2 {
                    if let Some(lsb) = st.last_sb {
                        let bdk = Self::bd_keys(&st.bdelta_hist, st.nbd, st.last_sb, st.last_obj_k);
                        let mut bd_entries: [Option<&Entry>; 12] = [None; 12];
                        for (i, key) in bdk.as_slice().iter().enumerate() {
                            bd_entries[i] = self.bdeltas.get(key);
                        }
                        blend_top_into(&bd_entries[..bdk.len], limit, self.branch, tmp);
                        for &(db, pv) in tmp.iter() {
                            if let Some(tv) =
                                beat_pos_to_time(&self.beats, lsb + db as f64 / TIME_UNITS_F)
                            {
                                let tok = self.ts_lo + tv;
                                if self.ts_lo <= tok
                                    && tok < self.ts_hi
                                    && st.last_time.map_or(true, |lt| tok >= lt)
                                {
                                    out_add(out, tok, pk * pv * 0.65);
                                }
                            }
                        }
                        self.value_list_into(k, st, vals, limit, tmp);
                        for &(sym, pv) in tmp.iter() {
                            if let Some(tok) = self.sym_token(st, sym) {
                                out_add(out, tok, pk * pv * 0.35);
                            }
                        }
                        continue;
                    }
                }
                // 3. Beat-delta conditioned HITSOUND
                if k == self.hs_kind && self.beats.len() >= 2 {
                    let hsk =
                        Self::hs_keys(vals[(k + 1) as usize], &st.bdelta_hist, st.nbd, st.last_sb);
                    let mut hs_entries: [Option<&Entry>; 12] = [None; 12];
                    for (i, key) in hsk.as_slice().iter().enumerate() {
                        hs_entries[i] = self.hs_bd.get(key);
                    }
                    blend_top_into(&hs_entries[..hsk.len], limit, self.branch, tmp);
                    for &(sym, pv) in tmp.iter() {
                        out_add(out, sym, pk * pv * 0.70);
                    }
                    self.value_list_into(k, st, vals, limit, tmp);
                    for &(sym, pv) in tmp.iter() {
                        out_add(out, sym, pk * pv * 0.30);
                    }
                    continue;
                }
                // 4. POS -> POS_REFINE memory
                if k == self.ref_kind && self.kind(st.prev_tok) == self.pos_kind {
                    if let Some(&lr) = self.pos_last_ref.get(&st.prev_tok) {
                        out_max(out, lr, pk * 0.25);
                    }
                    if let Some(e_pr) = self.pos_to_ref.get(&st.prev_tok) {
                        let tot = (e_pr.total + 1) as f64;
                        for &idx in e_pr.order.iter().take(4) {
                            let rtok = e_pr.syms[idx as usize];
                            let cnt = e_pr.counts[idx as usize] as f64;
                            out_max(out, rtok, pk * 0.22 * cnt / tot);
                        }
                    }
                    let own_r = vals[(self.ref_kind + 1) as usize];
                    if own_r.n > 0 {
                        out_max(out, own_r.v[(own_r.n - 1) as usize], pk * 0.085);
                    }
                }
                // 5. Context-adaptive POS recency
                if k == self.pos_kind && st.np > 0 {
                    let e_ctx = self
                        .pos_lag_ctx
                        .get(&st.last_obj_k)
                        .or_else(|| self.pos_lag_ctx.get(&-1));
                    if let Some(e) = e_ctx {
                        let tot = (e.total + 1) as f64;
                        let np = st.np as usize;
                        for &idx in &e.order {
                            let lag = e.syms[idx as usize];
                            if lag >= 1 && (lag as usize) <= np {
                                let pw = (e.counts[idx as usize] as f64) / tot;
                                let ptok = st.pos_hist[np - lag as usize];
                                out_max(out, ptok, pk * pw);
                            }
                        }
                    }
                }
            }
            self.value_list_into(k, st, vals, limit, tmp);
            for &(sym, pv) in tmp.iter() {
                if let Some(tok) = self.sym_token(st, sym) {
                    out_add(out, tok, pk * pv);
                }
            }
        }
        if out.len() > 1 {
            out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            out.truncate(self.branch);
        }
    }

    /// `plan`: tree of guesses under the last observed token, grown best-first.
    /// The share of echoes of this sort and kind that were the token drawn.
    fn echo_rate(&self, sort: u8, tok: i64) -> f64 {
        let prior = ECHO_PRIOR[sort as usize];
        let Some(e) = self.echo_hits.get(&(sort, self.kind(tok))) else {
            return prior;
        };

        return (e[0] as f64 + prior * ECHO_PRIOR_WEIGHT) / (e[1] as f64 + ECHO_PRIOR_WEIGHT);
    }

    /// What the previous round says about the tokens after the one it ended on.
    ///
    /// A round ends at a row whose sample is none of its guessed children. The rows below those
    /// children, and the rows of every other dead branch that reach as deep, were computed with
    /// a wrong token somewhere in their prefix, but each drew with the uniform of its own
    /// position and with the model's real view of the audio. Such a draw (an "echo") is often
    /// the token the model emits at that position once the prefix is right.
    ///
    /// `samples`: the token drawn at every row of the previous round (-1: not drawn).
    /// `path`: its confirmed rows. Also scores the echoes the previous plan used against what
    /// was drawn.
    fn read_echo(&mut self, samples: &[i64], path: &[i64], echo: &mut Echo) {
        echo.live = false;
        if !self.last.live || samples.is_empty() {
            return;
        }
        let Some(&end) = path.last() else {
            return;
        };

        let n_rows = self.last.toks.len().min(samples.len());
        if end as usize >= n_rows {
            return;
        }

        for &r in path {
            let r = r as usize;
            if r >= n_rows || samples[r] < 0 {
                continue;
            }
            let Some((sort, tok)) = self.last.used[r] else {
                continue;
            };

            let kind = self.kind(tok);
            let e = self.echo_hits.entry((sort, kind)).or_insert([0, 0]);
            e[0] += (tok == samples[r]) as u32;
            e[1] += 1;
        }

        let d = self.last.depth[end as usize];
        echo.below.clear();
        echo.usable.clear();
        for r in 0..n_rows {
            echo.below.push(self.last.depth[r] - d - 1);
            echo.usable.push(!path.contains(&(r as i64)) && samples[r] >= 0 && self.last.depth[r] > d);
        }
        echo.wrong = (1..n_rows)
            .find(|&r| echo.usable[r] && self.last.parent[r] == end)
            .map_or(-1, |r| r as i64);
        echo.live = true;
    }

    /// The previous round's row for `tok` below its row `old`.
    fn echo_below(&self, echo: &Echo, old: i64, tok: i64) -> Option<i64> {
        return (1..echo.usable.len())
            .find(|&r| echo.usable[r] && self.last.parent[r] == old && self.last.toks[r] == tok)
            .map(|r| r as i64);
    }

    /// A dead row of the previous round for `tok` at this depth below the new known token, or -1.
    fn echo_at(&self, echo: &Echo, depth: i64, tok: i64) -> i64 {
        return (1..echo.usable.len())
            .find(|&r| echo.usable[r] && echo.below[r] == depth && self.last.toks[r] == tok)
            .map_or(-1, |r| r as i64);
    }

    /// Where the row for `tok` at `depth`, below a row with the echo source `above`, finds its echo.
    fn echo_source(&self, echo: &Echo, above: (i64, u8), depth: i64, tok: i64) -> (i64, u8) {
        if !echo.live {
            return (-1, ECHO_LOOSE);
        }

        let (old, sort) = above;
        if old >= 0 {
            if let Some(r) = self.echo_below(echo, old, tok) {
                return (r, if sort == ECHO_LOOSE { ECHO_LOOSE } else { ECHO_EXACT });
            }
        }

        return (self.echo_at(echo, depth, tok), ECHO_LOOSE);
    }

    /// The candidate list `cl` with the echo `tok` mixed in at the rate echoes of its sort are right.
    fn echoed_into(&self, cl: &[(i64, f64)], tok: i64, sort: u8, out: &mut Vec<(i64, f64)>) {
        let rate = self.echo_rate(sort, tok);
        out.clear();
        out.push((tok, rate));
        for &(t, p) in cl {
            out_add(out, t, (1.0 - rate) * p);
        }
        if out.len() > 1 {
            out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)); // stable
            out.truncate(self.branch);
        }
    }

    /// The candidates below `row`, appended to the plan's lists. -> the list's index, None if empty.
    fn list_candidates(&self, sc: &mut PlanScratch, row: usize, samples: &[i64]) -> Option<usize> {
        let nk = self.n_kinds;
        let head = sc.heads[row];
        self.candidates_into(
            &head,
            &sc.vals_arena[row * nk..(row + 1) * nk],
            &mut sc.likely,
            &mut sc.tmp_blend,
            &mut sc.out_buf,
        );

        let (old, sort) = sc.src[row];
        if old >= 0 {
            let tok = samples[old as usize];
            sc.used[row] = Some((sort, tok));
            self.echoed_into(&sc.out_buf, tok, sort, &mut sc.echo_buf);
            std::mem::swap(&mut sc.out_buf, &mut sc.echo_buf);
        }
        if sc.out_buf.is_empty() {
            return None;
        }

        let start = sc.list_items.len();
        sc.list_items.extend_from_slice(&sc.out_buf);
        sc.list_ranges.push((start, sc.list_items.len()));

        return Some(sc.list_ranges.len() - 1);
    }

    /// Append the row for `tok` below `par` with path probability `p`. -> its index.
    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &self,
        sc: &mut PlanScratch,
        toks: &mut Vec<i64>,
        parent: &mut Vec<i64>,
        depth: &mut Vec<i64>,
        par: usize,
        tok: i64,
        p: f64,
    ) -> usize {
        let nk = self.n_kinds;
        let row = toks.len();
        toks.push(tok);
        parent.push(par as i64);
        depth.push(depth[par] + 1);
        sc.prob.push(p);

        let mut head = sc.heads[par];
        let at = sc.vals_arena.len();
        sc.vals_arena.extend_from_within(par * nk..(par + 1) * nk);
        self.advance_parts(&mut head, &mut sc.vals_arena[at..at + nk], tok);
        sc.heads.push(head);

        sc.used.push(None);
        let src = self.echo_source(&sc.echo, sc.src[par], depth[row], tok);
        sc.src.push(src);

        return row;
    }

    /// Tree of guesses under the last observed token, as `_Speculator.plan` in mlx_decode.py.
    /// `samples`, `path`: the tokens drawn in the previous round of this window and its
    /// confirmed rows, or empty.
    fn plan(
        &mut self,
        max_rows: usize,
        max_depth: i64,
        samples: &[i64],
        path: &[i64],
        toks: &mut Vec<i64>,
        parent: &mut Vec<i64>,
        depth: &mut Vec<i64>,
    ) {
        toks.clear();
        parent.clear();
        depth.clear();
        toks.push(-1);
        parent.push(-1);
        depth.push(0);

        let mut sc = std::mem::take(&mut self.scratch);
        self.read_echo(samples, path, &mut sc.echo);
        self.last.live = false;
        if max_rows <= 1 || max_depth <= 0 {
            self.scratch = sc;
            return;
        }

        sc.prob.clear();
        sc.heads.clear();
        sc.vals_arena.clear();
        sc.list_items.clear();
        sc.list_ranges.clear();
        sc.heap.clear();
        sc.src.clear();
        sc.used.clear();

        sc.prob.push(1.0);
        sc.heads.push(self.head);
        sc.vals_arena.extend_from_slice(&self.vals);
        sc.used.push(None);
        let root = match (sc.echo.live, sc.echo.wrong) {
            (false, _) => (-1, ECHO_LOOSE),
            (true, wrong) if wrong >= 0 => (wrong, ECHO_OWN_WRONG),
            (true, _) => (self.echo_at(&sc.echo, 0, self.head.prev_tok), ECHO_LOOSE),
        };
        sc.src.push(root);

        let mut tie = 0u64;
        if let Some(cl) = self.list_candidates(&mut sc, 0, samples) {
            sc.heap.push(HeapItem {
                neg_p: -sc.list_items[sc.list_ranges[cl].0].1,
                tie: 0,
                par: 0,
                cl,
                ci: 0,
            });
        }

        let mut target = max_rows;
        while toks.len() < target {
            let Some(it) = sc.heap.pop() else { break };
            let p = -it.neg_p;
            if p < self.floor && target == max_rows {
                let n = toks.len() as i64;
                target = self
                    .row_sizes
                    .iter()
                    .copied()
                    .find(|&sz| sz >= n)
                    .map(|v| v as usize)
                    .unwrap_or(max_rows);
                target = target.min(max_rows);
                if toks.len() >= target {
                    break;
                }
            }

            let (l_start, l_end) = sc.list_ranges[it.cl];
            if it.ci + 1 < l_end - l_start {
                tie += 1;
                sc.heap.push(HeapItem {
                    neg_p: -sc.prob[it.par] * sc.list_items[l_start + it.ci + 1].1,
                    tie,
                    par: it.par,
                    cl: it.cl,
                    ci: it.ci + 1,
                });
            }
            if depth[it.par] >= max_depth {
                continue;
            }

            let tok = sc.list_items[l_start + it.ci].0;
            let row = self.add_row(&mut sc, toks, parent, depth, it.par, tok, p);
            if depth[row] >= max_depth {
                continue;
            }
            let Some(cl) = self.list_candidates(&mut sc, row, samples) else {
                continue;
            };

            tie += 1;
            sc.heap.push(HeapItem {
                neg_p: -p * sc.list_items[sc.list_ranges[cl].0].1,
                tie,
                par: row,
                cl,
                ci: 0,
            });
        }

        self.last.toks.clone_from(toks);
        self.last.parent.clone_from(parent);
        self.last.depth.clone_from(depth);
        std::mem::swap(&mut self.last.used, &mut sc.used);
        self.last.live = true;
        self.scratch = sc;
    }
}

// ---------------------------------------------------------------- the host side of a CUDA round
pub struct Session {
    sp: *mut Speculator,
    hi: *mut i64,
    hf: *mut f32,
    hout: *const i64,
    o_tok: usize,
    o_dep: usize,
    o_ts: usize,
    o_act: usize,
    o_anc: usize,
    o_src: usize,
    o_last: usize,
    max_chain: usize,
    rand: Vec<f32>,
    total: i64,
    tokens: Vec<i64>,
    mono_last: i64,
    mono_active: bool,
    sos: Vec<i64>,
    eos: Vec<i64>,
    pos: i64,
    cap: i64,
    max_rows: i64,
    row_sizes: Vec<i64>,
    pad: i64,
    toks: Vec<i64>,
    parent: Vec<i64>,
    depth: Vec<i64>,
    base: usize,
}

impl Session {
    fn sp(&self) -> &mut Speculator {
        unsafe { &mut *self.sp }
    }

    fn mono_after(&self, st: (i64, bool), t: i64) -> (i64, bool) {
        let sp = self.sp();
        if sp.ts_lo <= t && t < sp.ts_hi {
            (t, true)
        } else if self.sos.contains(&t) {
            (st.0, false)
        } else {
            st
        }
    }

    fn take(&mut self, tok: i64) {
        self.tokens.push(tok);
        let st = self.mono_after((self.mono_last, self.mono_active), tok);
        self.mono_last = st.0;
        self.mono_active = st.1;
        self.sp().observe(tok);
    }

    /// Emit the token that is known for sure, then plan and write the next round.
    /// `samples`, `path`: what the round before drew and confirmed (empty before the first).
    /// -> rows of the round, or 0 when the window is finished.
    fn emit_and_plan(&mut self, cur: i64, samples: &[i64], path: &[i64]) -> i64 {
        self.take(cur);
        let budget = self.total - self.tokens.len() as i64;
        if self.eos.contains(&cur) || budget <= 0 {
            return 0;
        }
        let room = self.max_rows.min(self.cap - self.pos);
        let (mut toks, mut parent, mut depth) = (
            std::mem::take(&mut self.toks),
            std::mem::take(&mut self.parent),
            std::mem::take(&mut self.depth),
        );
        self.sp().plan(
            room.max(0) as usize,
            (budget - 1).min(self.max_chain as i64 - 1),
            samples,
            path,
            &mut toks,
            &mut parent,
            &mut depth,
        );
        toks[0] = cur;
        // _pad_rows
        let n = toks.len() as i64;
        let mut size = self
            .row_sizes
            .iter()
            .copied()
            .find(|&sz| sz >= n)
            .unwrap_or(n);
        if size > room {
            size = self
                .row_sizes
                .iter()
                .copied()
                .filter(|&sz| sz <= room)
                .max()
                .unwrap_or(1);
            toks.truncate(size as usize);
            parent.truncate(size as usize);
            depth.truncate(size as usize);
        }
        while (toks.len() as i64) < size {
            toks.push(self.pad);
            parent.push(0);
            depth.push(1);
        }
        let r_n = toks.len();
        self.base = self.tokens.len();
        // _fill_round
        unsafe {
            let hi = self.hi;
            *hi = self.pos;
            let mut states = [(0i64, false); 64];
            let mut anc = [0i64; 64];
            states[0] = (self.mono_last, self.mono_active);
            anc[0] = 1;
            for r in 1..r_n {
                let p = parent[r] as usize;
                states[r] = self.mono_after(states[p], toks[r]);
                anc[r] = (1i64 << r) | anc[p];
            }
            let last = self.rand.len().saturating_sub(1);
            for r in 0..r_n {
                *hi.add(self.o_tok + r) = toks[r];
                *hi.add(self.o_dep + r) = depth[r];
                *hi.add(self.o_ts + r) = states[r].0;
                *hi.add(self.o_act + r) = states[r].1 as i64;
                *hi.add(self.o_anc + r) = anc[r];
                *self.hf.add(r) = self.rand[(self.base + depth[r] as usize).min(last)];
            }
        }
        self.toks = toks;
        self.parent = parent;
        self.depth = depth;
        r_n as i64
    }

    /// After a round ran: walk the tree with the sampled tokens, commit, plan the next round.
    /// -> rows of the next round, 0 when finished, -1 when row info[0] needs an exact redraw
    /// (its uniform is rand[info[1]]; write the token to hout[row] and call again).
    fn after_round(&mut self, info: &mut [i64; 2]) -> i64 {
        let r_n = self.toks.len();
        let hout = unsafe { std::slice::from_raw_parts(self.hout, r_n) };
        let mut node = 0usize;
        let mut path = [0i64; 64];
        let mut path_len = 1usize;
        let mut emitted = [0i64; 64];
        let mut emit_len = 0usize;
        let mut done = false;
        let sample;
        loop {
            let s = hout[node];
            if s < 0 {
                info[0] = node as i64;
                info[1] = (self.base + self.depth[node] as usize) as i64;
                return -1;
            }
            let child = (1..r_n)
                .rev()
                .find(|&r| self.parent[r] == node as i64 && self.toks[r] == s);
            let Some(child) = child else {
                sample = s;
                break;
            };
            emitted[emit_len] = s;
            emit_len += 1;
            if self.eos.contains(&s) || self.total - (self.tokens.len() + emit_len) as i64 <= 0 {
                done = true;
                sample = s;
                break;
            }
            node = child;
            path[path_len] = child as i64;
            path_len += 1;
        }
        for &t in &emitted[..emit_len] {
            self.take(t);
        }
        if done {
            return 0;
        }
        // _confirm
        let (pos0, m) = (self.pos, path_len);
        unsafe {
            let hi = self.hi;
            *hi.add(1) = m as i64;
            *hi.add(2) = pos0;
            for (j, &r) in path[..path_len].iter().enumerate() {
                *hi.add(self.o_src + j) = pos0 + r;
            }
            for j in m..(self.o_last - self.o_src) {
                *hi.add(self.o_src + j) = (pos0 + j as i64).min(self.cap - 1);
            }
        }
        self.pos = pos0 + m as i64;
        self.emit_and_plan(sample, hout, &path[..path_len])
    }
}

// ---------------------------------------------------------------- C ABI
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

#[no_mangle]
pub extern "C" fn tp_abi() -> i32 {
    5
}

#[no_mangle]
pub unsafe extern "C" fn tp_new(
    kind_of: *const i32,
    n: usize,
    ts_lo: i64,
    ts_hi: i64,
    floor: f64,
    branch: i64,
    row_sizes: *const i64,
    n_sizes: usize,
    extra_ranges: *const i64,
    n_ranges: usize,
) -> *mut Speculator {
    Box::into_raw(Box::new(Speculator::new(
        slice(kind_of, n).to_vec(),
        ts_lo,
        ts_hi,
        floor,
        branch as usize,
        slice(row_sizes, n_sizes).to_vec(),
        slice(extra_ranges, n_ranges),
    )))
}

#[no_mangle]
pub unsafe extern "C" fn tp_free(sp: *mut Speculator) {
    if !sp.is_null() {
        drop(Box::from_raw(sp));
    }
}

#[no_mangle]
pub unsafe extern "C" fn tp_start_window(sp: *mut Speculator, prompt: *const i64, n: usize) {
    (*sp).start_window(slice(prompt, n));
}

#[no_mangle]
pub unsafe extern "C" fn tp_observe(sp: *mut Speculator, tok: i64) {
    (*sp).observe(tok);
}

/// `samples`, `path`: what the previous round of the window drew and confirmed (see
/// `Speculator::plan`), or empty.
/// -> number of rows written to toks / parent / depth (each with room for max_rows).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tp_plan(
    sp: *mut Speculator,
    max_rows: i64,
    max_depth: i64,
    samples: *const i64,
    n_samples: usize,
    path: *const i64,
    n_path: usize,
    toks: *mut i64,
    parent: *mut i64,
    depth: *mut i64,
) -> i64 {
    let (mut t, mut p, mut d) = (Vec::new(), Vec::new(), Vec::new());
    (*sp).plan(
        max_rows.max(0) as usize,
        max_depth,
        slice(samples, n_samples),
        slice(path, n_path),
        &mut t,
        &mut p,
        &mut d,
    );
    for i in 0..t.len() {
        *toks.add(i) = t[i];
        *parent.add(i) = p[i];
        *depth.add(i) = d[i];
    }
    t.len() as i64
}

/// cfg = [o_tok, o_dep, o_ts, o_act, o_anc, o_src, o_last, max_chain, total, pos, cap, max_rows, pad,
///        mono_last, mono_active]
#[no_mangle]
pub unsafe extern "C" fn tp_session(
    sp: *mut Speculator,
    hi: *mut i64,
    hf: *mut f32,
    hout: *const i64,
    cfg: *const i64,
    rand: *const f32,
    n_rand: usize,
    sos: *const i64,
    n_sos: usize,
    eos: *const i64,
    n_eos: usize,
    row_sizes: *const i64,
    n_sizes: usize,
) -> *mut Session {
    let c = slice(cfg, 15);
    Box::into_raw(Box::new(Session {
        sp,
        hi,
        hf,
        hout,
        o_tok: c[0] as usize,
        o_dep: c[1] as usize,
        o_ts: c[2] as usize,
        o_act: c[3] as usize,
        o_anc: c[4] as usize,
        o_src: c[5] as usize,
        o_last: c[6] as usize,
        max_chain: c[7] as usize,
        rand: slice(rand, n_rand).to_vec(),
        total: c[8],
        tokens: Vec::new(),
        mono_last: c[13],
        mono_active: c[14] != 0,
        sos: slice(sos, n_sos).to_vec(),
        eos: slice(eos, n_eos).to_vec(),
        pos: c[9],
        cap: c[10],
        max_rows: c[11],
        row_sizes: slice(row_sizes, n_sizes).to_vec(),
        pad: c[12],
        toks: Vec::new(),
        parent: Vec::new(),
        depth: Vec::new(),
        base: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn tp_session_free(s: *mut Session) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn tp_begin(s: *mut Session, first: i64) -> i64 {
    (*s).emit_and_plan(first, &[], &[])
}

#[no_mangle]
pub unsafe extern "C" fn tp_after_round(s: *mut Session, info: *mut i64) -> i64 {
    let mut i = [0i64; 2];
    let r = (*s).after_round(&mut i);
    *info = i[0];
    *info.add(1) = i[1];
    *info.add(2) = (*s).pos;
    r
}

#[no_mangle]
pub unsafe extern "C" fn tp_pos(s: *const Session) -> i64 {
    (*s).pos
}

#[no_mangle]
pub unsafe extern "C" fn tp_mono(s: *const Session, out: *mut i64) {
    *out = (*s).mono_last;
    *out.add(1) = (*s).mono_active as i64;
}

#[no_mangle]
pub unsafe extern "C" fn tp_tokens(s: *const Session, out: *mut i64, room: usize) -> usize {
    let t = &(*s).tokens;
    for (i, &v) in t.iter().take(room).enumerate() {
        *out.add(i) = v;
    }
    t.len()
}
