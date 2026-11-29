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
                    self.index = Some(self.syms.iter().enumerate().map(|(j, &s)| (s, j as u32)).collect());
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
fn blend_top(entries: &[Option<&Entry>], limit: f64, k: usize) -> Vec<(i64, f64)> {
    let mut w = 1.0f64;
    let mut seen: Vec<&Entry> = Vec::with_capacity(entries.len());
    let mut cands: Vec<(i64, f64)> = Vec::with_capacity(k * 2);
    for e in entries.iter().flatten() {
        let tot = (e.total + 1) as f64;
        let mut taken = 0;
        for &idx in &e.order {
            let sym = e.syms[idx as usize];
            if seen.iter().any(|s| s.find(sym).is_some()) {
                continue;
            }
            cands.push((sym, w * (e.counts[idx as usize] as f64) / tot));
            taken += 1;
            if taken == k {
                break;
            }
        }
        seen.push(e);
        w /= tot;
        if w < limit {
            break;
        }
    }
    if cands.len() > 1 {
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)); // stable
        cands.truncate(k);
    }
    cands
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct KindKey {
    n: u8,
    k: [i32; 8],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ValueKey {
    kind: i32,
    n: u8,
    own: [i64; 3],
    gap_tag: u8, // 0: key without a gap, 1: gap is None, 2: gap is a number
    gap: i64,
}

#[derive(Clone, Copy, Default)]
struct Recent {
    n: u8,
    v: [i64; 3],
}

#[derive(Clone)]
struct State {
    kinds: [i32; 8],
    nk: u8,
    vals: Vec<Recent>, // by kind + 1
    last_time: Option<i64>,
    gap: Option<i64>,
}

struct Speculator {
    kind_of: Vec<i32>,
    ts_lo: i64,
    ts_hi: i64,
    floor: f64,
    branch: usize,
    row_sizes: Vec<i64>,
    time_kind: i32,
    n_kinds: usize,
    kinds: Map<KindKey, Entry>,
    values: Map<ValueKey, Entry>,
    state: State,
    windows: u64,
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
        o.neg_p.partial_cmp(&self.neg_p).unwrap_or(Ordering::Equal).then(o.tie.cmp(&self.tie))
    }
}

impl Speculator {
    fn new(kind_of: Vec<i32>, ts_lo: i64, ts_hi: i64, floor: f64, branch: usize, row_sizes: Vec<i64>) -> Self {
        let time_kind = kind_of[ts_lo as usize];
        let n_kinds = (kind_of.iter().copied().max().unwrap_or(0).max(0) + 2) as usize;
        let state = Self::empty_state(n_kinds);
        Speculator { kind_of, ts_lo, ts_hi, floor, branch, row_sizes, time_kind, n_kinds,
                     kinds: Map::default(), values: Map::default(), state, windows: 0 }
    }

    fn empty_state(n_kinds: usize) -> State {
        State { kinds: [0; 8], nk: 0, vals: vec![Recent::default(); n_kinds], last_time: None, gap: None }
    }

    #[inline]
    fn kind(&self, tok: i64) -> i32 {
        if tok >= 0 && (tok as usize) < self.kind_of.len() { self.kind_of[tok as usize] } else { -1 }
    }

    /// `_advance` in place -> (kind, symbol).
    fn advance(&self, st: &mut State, tok: i64) -> (i32, i64) {
        let k = self.kind(tok);
        let sym = if k == self.time_kind {
            let s = match st.last_time { Some(l) => GAP + tok - l, None => -1 };
            st.last_time = Some(tok);
            st.gap = Some(s);
            s
        } else {
            tok
        };
        let r = &mut st.vals[(k + 1) as usize];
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
        (k, sym)
    }

    fn kind_keys(st: &State, out: &mut Vec<KindKey>) {
        out.clear();
        let n = st.nk as usize;
        for &o in &KIND_ORDERS {
            if n >= o {
                let mut k = [0i32; 8];
                k[..o].copy_from_slice(&st.kinds[n - o..n]);
                out.push(KindKey { n: o as u8, k });
            }
        }
    }

    fn value_keys(&self, k: i32, own: Recent, gap: Option<i64>, out: &mut Vec<ValueKey>) {
        out.clear();
        let len = own.n as usize;
        for n in (0..=len).rev() {
            let mut v = [0i64; 3];
            v[..n].copy_from_slice(&own.v[len - n..len]);
            if k != self.time_kind {
                let (tag, g) = match gap { Some(g) => (2u8, g), None => (1u8, 0) };
                out.push(ValueKey { kind: k, n: n as u8, own: v, gap_tag: tag, gap: g });
            }
            out.push(ValueKey { kind: k, n: n as u8, own: v, gap_tag: 0, gap: 0 });
        }
    }

    fn observe(&mut self, tok: i64) {
        let mut kk = Vec::with_capacity(5);
        Self::kind_keys(&self.state, &mut kk);
        let k = self.kind(tok);
        let own = self.state.vals[(k + 1) as usize];
        let gap = self.state.gap;
        let mut vk = Vec::with_capacity(8);
        self.value_keys(k, own, gap, &mut vk);
        let mut st = std::mem::replace(&mut self.state, Self::empty_state(0));
        let (_, sym) = self.advance(&mut st, tok);
        self.state = st;
        for key in kk {
            self.kinds.entry(key).or_default().add(k as i64);
        }
        for key in vk {
            self.values.entry(key).or_default().add(sym);
        }
    }

    fn start_window(&mut self, prompt: &[i64]) {
        let learn = self.windows == 0;
        self.windows += 1;
        self.state = Self::empty_state(self.n_kinds);
        if learn {
            for &t in prompt {
                self.observe(t);
            }
            return;
        }
        let mut st = Self::empty_state(self.n_kinds);
        for &t in prompt {
            self.advance(&mut st, t);
        }
        self.state = st;
    }

    fn value_list(&self, k: i32, st: &State, limit: f64) -> Vec<(i64, f64)> {
        let mut keys = Vec::with_capacity(8);
        self.value_keys(k, st.vals[(k + 1) as usize], st.gap, &mut keys);
        let entries: Vec<Option<&Entry>> = keys.iter().map(|key| self.values.get(key)).collect();
        blend_top(&entries, limit, self.branch)
    }

    #[inline]
    fn sym_token(&self, st: &State, sym: i64) -> Option<i64> {
        if sym >= GAP / 2 {
            let last = st.last_time?;
            let tok = last + sym - GAP;
            if self.ts_lo <= tok && tok < self.ts_hi { Some(tok) } else { None }
        } else if sym < 0 {
            None
        } else {
            Some(sym)
        }
    }

    /// `_candidates`: likely next tokens from `st` as (token, probability), best first.
    fn candidates(&self, st: &State) -> Vec<(i64, f64)> {
        let limit = self.floor * 0.5;
        let mut keys = Vec::with_capacity(5);
        Self::kind_keys(st, &mut keys);
        let entries: Vec<Option<&Entry>> = keys.iter().map(|key| self.kinds.get(key)).collect();
        let mut likely = blend_top(&entries, limit, 2);
        likely.retain(|kv| kv.1 >= self.floor);
        if likely.len() == 1 {
            let (k, pk) = (likely[0].0 as i32, likely[0].1);
            let mut res = Vec::with_capacity(self.branch);
            for (sym, pv) in self.value_list(k, st, limit) {
                if let Some(tok) = self.sym_token(st, sym) {
                    res.push((tok, pk * pv));
                }
            }
            res.truncate(self.branch);
            return res;
        }
        let mut out: Vec<(i64, f64)> = Vec::new();
        for &(k, pk) in &likely {
            for (sym, pv) in self.value_list(k as i32, st, limit) {
                if let Some(tok) = self.sym_token(st, sym) {
                    match out.iter_mut().find(|e| e.0 == tok) {
                        Some(e) => e.1 += pk * pv,
                        None => out.push((tok, 0.0 + pk * pv)),
                    }
                }
            }
        }
        if out.len() > 1 {
            out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            out.truncate(self.branch);
        }
        out
    }

    /// `plan`: tree of guesses under the last observed token, grown best-first.
    fn plan(&self, max_rows: usize, max_depth: i64, toks: &mut Vec<i64>, parent: &mut Vec<i64>, depth: &mut Vec<i64>) {
        toks.clear();
        parent.clear();
        depth.clear();
        toks.push(-1);
        parent.push(-1);
        depth.push(0);
        if max_rows <= 1 || max_depth <= 0 {
            return;
        }
        let mut prob: Vec<f64> = vec![1.0];
        let mut states: Vec<State> = vec![self.state.clone()];
        let mut lists: Vec<Vec<(i64, f64)>> = Vec::new();
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
        let mut tie = 0u64;
        let cl = self.candidates(&self.state);
        if !cl.is_empty() {
            heap.push(HeapItem { neg_p: -cl[0].1, tie: 0, par: 0, cl: 0, ci: 0 });
            lists.push(cl);
        }
        let mut target = max_rows;
        while toks.len() < target {
            let Some(it) = heap.pop() else { break };
            let p = -it.neg_p;
            if p < self.floor && target == max_rows {
                let n = toks.len() as i64;
                target = self.row_sizes.iter().copied().find(|&sz| sz >= n).map(|v| v as usize).unwrap_or(max_rows);
                target = target.min(max_rows);
                if toks.len() >= target {
                    break;
                }
            }
            if it.ci + 1 < lists[it.cl].len() {
                tie += 1;
                heap.push(HeapItem { neg_p: -prob[it.par] * lists[it.cl][it.ci + 1].1, tie, par: it.par, cl: it.cl, ci: it.ci + 1 });
            }
            if depth[it.par] >= max_depth {
                continue;
            }
            let row = toks.len();
            let tok = lists[it.cl][it.ci].0;
            toks.push(tok);
            parent.push(it.par as i64);
            depth.push(depth[it.par] + 1);
            prob.push(p);
            let mut st = states[it.par].clone();
            self.advance(&mut st, tok);
            if depth[row] < max_depth {
                let nxt = self.candidates(&st);
                if !nxt.is_empty() {
                    tie += 1;
                    heap.push(HeapItem { neg_p: -p * nxt[0].1, tie, par: row, cl: lists.len(), ci: 0 });
                    lists.push(nxt);
                }
            }
            states.push(st);
        }
    }
}

// ---------------------------------------------------------------- the host side of a CUDA round
struct Session {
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
    /// -> rows of the round, or 0 when the window is finished.
    fn emit_and_plan(&mut self, cur: i64) -> i64 {
        self.take(cur);
        let budget = self.total - self.tokens.len() as i64;
        if self.eos.contains(&cur) || budget <= 0 {
            return 0;
        }
        let room = self.max_rows.min(self.cap - self.pos);
        let (mut toks, mut parent, mut depth) = (std::mem::take(&mut self.toks), std::mem::take(&mut self.parent), std::mem::take(&mut self.depth));
        self.sp().plan(room.max(0) as usize, (budget - 1).min(self.max_chain as i64 - 1), &mut toks, &mut parent, &mut depth);
        toks[0] = cur;
        // _pad_rows
        let n = toks.len() as i64;
        let mut size = self.row_sizes.iter().copied().find(|&sz| sz >= n).unwrap_or(n);
        if size > room {
            size = self.row_sizes.iter().copied().filter(|&sz| sz <= room).max().unwrap_or(1);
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
            let mut states: Vec<(i64, bool)> = Vec::with_capacity(r_n);
            let mut anc: Vec<i64> = Vec::with_capacity(r_n);
            states.push((self.mono_last, self.mono_active));
            anc.push(1);
            for r in 1..r_n {
                let p = parent[r] as usize;
                states.push(self.mono_after(states[p], toks[r]));
                anc.push((1i64 << r) | anc[p]);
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
        let mut path: Vec<usize> = vec![0];
        let mut emitted: Vec<i64> = Vec::new();
        let mut done = false;
        let sample;
        loop {
            let s = hout[node];
            if s < 0 {
                info[0] = node as i64;
                info[1] = (self.base + self.depth[node] as usize) as i64;
                return -1;
            }
            let child = (1..r_n).rev().find(|&r| self.parent[r] == node as i64 && self.toks[r] == s);
            let Some(child) = child else {
                sample = s;
                break;
            };
            emitted.push(s);
            if self.eos.contains(&s) || self.total - (self.tokens.len() + emitted.len()) as i64 <= 0 {
                done = true;
                sample = s;
                break;
            }
            node = child;
            path.push(child);
        }
        for &t in &emitted {
            self.take(t);
        }
        if done {
            return 0;
        }
        // _confirm
        let (pos0, m) = (self.pos, path.len());
        unsafe {
            let hi = self.hi;
            *hi.add(1) = m as i64;
            *hi.add(2) = pos0;
            for (j, &r) in path.iter().enumerate() {
                *hi.add(self.o_src + j) = pos0 + r as i64;
            }
            for j in m..(self.o_last - self.o_src) {
                *hi.add(self.o_src + j) = (pos0 + j as i64).min(self.cap - 1);
            }
        }
        self.pos = pos0 + m as i64;
        self.emit_and_plan(sample)
    }
}

// ---------------------------------------------------------------- C ABI
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { std::slice::from_raw_parts(p, n) }
}

#[no_mangle]
pub extern "C" fn tp_abi() -> i32 {
    3
}

#[no_mangle]
pub unsafe extern "C" fn tp_new(kind_of: *const i32, n: usize, ts_lo: i64, ts_hi: i64, floor: f64, branch: i64,
                                row_sizes: *const i64, n_sizes: usize) -> *mut Speculator {
    Box::into_raw(Box::new(Speculator::new(slice(kind_of, n).to_vec(), ts_lo, ts_hi, floor, branch as usize,
                                           slice(row_sizes, n_sizes).to_vec())))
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

/// -> number of rows written to toks / parent / depth (each with room for max_rows).
#[no_mangle]
pub unsafe extern "C" fn tp_plan(sp: *mut Speculator, max_rows: i64, max_depth: i64, toks: *mut i64, parent: *mut i64,
                                 depth: *mut i64) -> i64 {
    let (mut t, mut p, mut d) = (Vec::new(), Vec::new(), Vec::new());
    (*sp).plan(max_rows.max(0) as usize, max_depth, &mut t, &mut p, &mut d);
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
pub unsafe extern "C" fn tp_session(sp: *mut Speculator, hi: *mut i64, hf: *mut f32, hout: *const i64, cfg: *const i64,
                                    rand: *const f32, n_rand: usize, sos: *const i64, n_sos: usize, eos: *const i64,
                                    n_eos: usize, row_sizes: *const i64, n_sizes: usize) -> *mut Session {
    let c = slice(cfg, 15);
    Box::into_raw(Box::new(Session {
        sp, hi, hf, hout,
        o_tok: c[0] as usize, o_dep: c[1] as usize, o_ts: c[2] as usize, o_act: c[3] as usize, o_anc: c[4] as usize,
        o_src: c[5] as usize, o_last: c[6] as usize, max_chain: c[7] as usize,
        rand: slice(rand, n_rand).to_vec(), total: c[8], tokens: Vec::new(),
        mono_last: c[13], mono_active: c[14] != 0,
        sos: slice(sos, n_sos).to_vec(), eos: slice(eos, n_eos).to_vec(),
        pos: c[9], cap: c[10], max_rows: c[11], row_sizes: slice(row_sizes, n_sizes).to_vec(), pad: c[12],
        toks: Vec::new(), parent: Vec::new(), depth: Vec::new(), base: 0,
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
    (*s).emit_and_plan(first)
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
