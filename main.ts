// Nonogram solver v2: exact DP line solving with seeded-dirty propagation,
// targeted probing (a value that contradicts is ruled out), and DFS that
// branches on whole line placements (fewest first) or a single cell.
// Deterministic: fixed orders, no clock, no random. Work is capped by
// counting line solves, never by time, so two runs agree.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;
let WORK_CAP = 600000; // line solves per instance (set per puzzle in solvePuzzle)

function parse(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// Scratch for the line DP, sized for the largest line we meet.
let FW = null, BW = null, SW = 0, SK = 0, MARK = null;
function dp(st, clue) {
  const L = st.length, k = clue.length;
  if (!FW || SW < L + 1 || SK < k + 1) {
    SW = Math.max(SW, L + 1); SK = Math.max(SK, k + 1);
    FW = new Uint8Array(SK * SW); BW = new Uint8Array(SK * (SW + 1));
  }
  const W = SW, W2 = SW + 1;
  // Boundary cells the loops below never write (stale values would leak
  // in from an earlier line): no block fits in an empty prefix/suffix.
  for (let j = 1; j <= k; j++) FW[j * W] = 0;
  for (let j = 0; j < k; j++) BW[j * W2 + L] = 0;
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && st[i - 1] === F) filled++;
    FW[i] = filled === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], row = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (FW[row + i - 1] && st[i - 1] !== F) ok = 1;
      else {
        const s = i - len;
        if (s >= 0) {
          let good = 1;
          for (let c = s; c < i; c++) if (st[c] === E) { good = 0; break; }
          if (good) {
            if (j === 1) ok = FW[s] ? 1 : 0;
            else if (s >= 1 && st[s - 1] !== F && FW[prev + s - 1]) ok = 1;
          }
        }
      }
      FW[row + i] = ok;
    }
  }
  if (!FW[k * W + L]) return null;
  filled = 0;
  for (let i = L; i >= 0; i--) {
    if (i < L && st[i] === F) filled++;
    BW[k * W2 + i] = filled === 0 ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], row = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (st[i] !== F && BW[row + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L) {
          let good = 1;
          for (let c = i; c < e; c++) if (st[c] === E) { good = 0; break; }
          if (good) {
            if (j === k - 1) ok = BW[k * W2 + e] ? 1 : 0;
            else if (e < L && st[e] !== F && BW[next + e + 1]) ok = 1;
          }
        }
      }
      BW[row + i] = ok;
    }
  }
  return { W, W2, k, L };
}

// Solve one line exactly. Writes forced cells into st.
// Returns -1 contradiction, else the number of cells newly forced.
function solveLine(st, clue, work) {
  work.n++;
  const d = dp(st, clue);
  if (!d) return -1;
  const { W, W2, k, L } = d;
  if (!MARK || MARK.length < L + 1) MARK = new Int16Array(L + 1);
  const mark = MARK;
  mark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      let good = 1;
      for (let c = s; c < s + len; c++) if (st[c] === E) { good = 0; break; }
      if (!good) continue;
      const left = j === 0 ? FW[s] : (s >= 1 && st[s - 1] !== F && FW[j * W + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? BW[k * W2 + e] : (e < L && st[e] !== F && BW[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let changed = 0, run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    if (st[c] !== U) continue;
    const canF = run > 0;
    let canE = 0;
    for (let j = 0; j <= k; j++) if (FW[j * W + c] && BW[j * W2 + c + 1]) { canE = 1; break; }
    if (canF && !canE) { st[c] = F; changed++; }
    else if (canE && !canF) { st[c] = E; changed++; }
    else if (!canF && !canE) return -1;
  }
  return changed;
}

// Count consistent placements of a line, capped at cap+1.
function countPlace(st, clue, cap) {
  const L = st.length, k = clue.length;
  const W = L + 1;
  const cnt = new Float64Array((k + 1) * W);
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && st[i - 1] === F) filled++;
    cnt[i] = filled === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], row = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (st[i - 1] !== F) v += cnt[row + i - 1];
      const s = i - len;
      if (s >= 0) {
        let good = 1;
        for (let c = s; c < i; c++) if (st[c] === E) { good = 0; break; }
        if (good) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && st[s - 1] !== F) v += cnt[prev + s - 1];
        }
      }
      cnt[row + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W + L];
}

// Per-cell filled/empty placement counts for one line (capped), from a
// counting forward/backward DP. Returns {fill, empty} Float64Arrays, or
// null on contradiction. The ratio fill/(fill+empty) is the line's
// marginal for the cell: exact for that line alone.
function lineMarginals(st, clue) {
  const L = st.length, k = clue.length;
  const CAP = 1e12;
  const W = L + 1, W2 = L + 2;
  const fc = new Float64Array((k + 1) * W);
  const bc = new Float64Array((k + 1) * W2);
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && st[i - 1] === F) filled++;
    fc[i] = filled === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], row = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (st[i - 1] !== F) v += fc[row + i - 1];
      const s = i - len;
      if (s >= 0) {
        let good = 1;
        for (let c = s; c < i; c++) if (st[c] === E) { good = 0; break; }
        if (good) {
          if (j === 1) v += fc[s];
          else if (s >= 1 && st[s - 1] !== F) v += fc[prev + s - 1];
        }
      }
      fc[row + i] = v > CAP ? CAP : v;
    }
  }
  if (fc[k * W + L] === 0) return null;
  filled = 0;
  for (let i = L; i >= 0; i--) {
    if (i < L && st[i] === F) filled++;
    bc[k * W2 + i] = filled === 0 ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], row = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (st[i] !== F) v += bc[row + i + 1];
      const e = i + len;
      if (e <= L) {
        let good = 1;
        for (let c = i; c < e; c++) if (st[c] === E) { good = 0; break; }
        if (good) {
          if (j === k - 1) v += bc[k * W2 + e];
          else if (e < L && st[e] !== F) v += bc[next + e + 1];
        }
      }
      bc[row + i] = v > CAP ? CAP : v;
    }
  }
  const fill = new Float64Array(L), empty = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (st[c] !== U) continue;
    let e = 0;
    for (let j = 0; j <= k; j++) e += fc[j * W + c] * bc[j * W2 + c + 1];
    empty[c] = e;
    let f = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        let good = 1;
        for (let cc = s; cc < s + len; cc++) if (st[cc] === E) { good = 0; break; }
        if (!good) continue;
        const left = j === 0 ? fc[s] : (s >= 1 && st[s - 1] !== F ? fc[j * W + s - 1] : 0);
        if (!left) continue;
        const ee = s + len;
        const right = j === k - 1 ? bc[k * W2 + ee] : (ee < L && st[ee] !== F ? bc[(j + 1) * W2 + ee + 1] : 0);
        if (!right) continue;
        f += left * right;
      }
    }
    fill[c] = f;
  }
  return { fill, empty };
}

// Enumerate all consistent placements of a line as block-start lists (cap+1 max).
function enumPlace(st, clue, cap) {
  const d = dp(st, clue);
  if (!d) return null;
  const { W, W2, k, L } = d;
  const out = [];
  const starts = new Array(k);
  (function rec(j, pos) {
    if (out.length > cap) return;
    if (j === k) {
      for (let c = pos; c < L; c++) if (st[c] === F) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      let good = 1;
      for (let c = s; c < s + len; c++) if (st[c] === E) { good = 0; break; }
      if (!good) continue;
      if (j > 0) {
        if (s === 0) continue;
        if (st[s - 1] === F) continue;
        for (let c = pos; c < s - 1; c++) if (st[c] === F) { good = 0; break; }
        if (!good) continue;
        if (!FW[j * W + s - 1]) continue;
      } else {
        for (let c = 0; c < s; c++) if (st[c] === F) { good = 0; break; }
        if (!good) continue;
        if (!FW[s]) continue;
      }
      const e = s + len;
      const right = j === k - 1 ? BW[k * W2 + e] : (e < L && st[e] !== F && BW[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
      if (out.length > cap) return;
    }
  })(0, 0);
  return out;
}

function getLine(g, w, h, isRow, idx, buf) {
  if (isRow) { for (let x = 0; x < w; x++) buf[x] = g[idx * w + x]; }
  else { for (let y = 0; y < h; y++) buf[y] = g[y * w + idx]; }
  return buf;
}
function putLine(g, w, h, isRow, idx, buf) {
  if (isRow) { for (let x = 0; x < w; x++) g[idx * w + x] = buf[x]; }
  else { for (let y = 0; y < h; y++) g[y * w + idx] = buf[y]; }
}
function lineUnknown(buf, n) {
  let c = 0;
  for (let i = 0; i < n; i++) if (buf[i] === U) c++;
  return c;
}

// Propagate line solving to a fixed point, solving only dirty lines that
// still have unknowns. rd/cd are consumed (cleared). Returns -1
// contradiction, 1 solved, 0 stuck.
function propagate(g, p, work, rd, cd) {
  const { w, h, rows, cols } = p;
  const line = new Int8Array(Math.max(w, h));
  for (;;) {
    let moved = false;
    for (let y = 0; y < h; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      getLine(g, w, h, true, y, line);
      let unk = 0;
      for (let x = 0; x < w; x++) if (line[x] === U) unk++;
      if (unk === 0) continue;
      if (work.n > WORK_CAP) return 0;
      const r = solveLine(line.subarray(0, w), rows[y], work);
      if (r < 0) return -1;
      if (r > 0) {
        // Only the columns whose cell actually changed get dirtied.
        for (let x = 0; x < w; x++)
          if (line[x] !== g[y * w + x]) { g[y * w + x] = line[x]; cd[x] = 1; }
        moved = true;
      }
    }
    for (let x = 0; x < w; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      getLine(g, w, h, false, x, line);
      let unk = 0;
      for (let y = 0; y < h; y++) if (line[y] === U) unk++;
      if (unk === 0) continue;
      if (work.n > WORK_CAP) return 0;
      const r = solveLine(line.subarray(0, h), cols[x], work);
      if (r < 0) return -1;
      if (r > 0) {
        // Only the rows whose cell actually changed get dirtied.
        for (let y = 0; y < h; y++)
          if (line[y] !== g[y * w + x]) { g[y * w + x] = line[y]; rd[y] = 1; }
        moved = true;
      }
    }
    if (!moved) break;
    if (work.n > WORK_CAP) return 0;
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 0;
  return 1;
}

// One trial: copy, set one cell, propagate only its row and column.
// Returns {grid, status}.
function trial(g, p, work, cell, value) {
  const g2 = g.slice();
  g2[cell] = value;
  const rd = new Uint8Array(p.h), cd = new Uint8Array(p.w);
  rd[(cell / p.w) | 0] = 1; cd[cell % p.w] = 1;
  const st = propagate(g2, p, work, rd, cd);
  return { grid: g2, status: st };
}

// Probing on a stuck grid (changed in place): try unknown cells both ways;
// a value that contradicts is ruled out (adopt the other trial's grid,
// which carries its propagations); cells both trials agree on are set.
// Repeats full passes until a pass moves nothing. Returns -1
// contradiction, 1 solved, 0 stuck.
function probe(g, p, work) {
  const { w, h } = p;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      if (work.n > WORK_CAP) return 0;
      const a = trial(g, p, work, cell, F);
      if (a.status === 1) { g.set(a.grid); return 1; }
      const b = trial(g, p, work, cell, E);
      if (b.status === 1) { g.set(b.grid); return 1; }
      if (work.n > WORK_CAP) return 0;
      if (a.status < 0 && b.status < 0) return -1;
      if (a.status < 0) { g.set(b.grid); moved = true; }
      else if (b.status < 0) { g.set(a.grid); moved = true; }
      else {
        // Cells both trials agree on are forced.
        let changed = false;
        const rd = new Uint8Array(h), cd = new Uint8Array(w);
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i];
            rd[(i / w) | 0] = 1; cd[i % w] = 1;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const st = propagate(g, p, work, rd, cd);
          if (st !== 0) return st;
        }
      }
    }
    if (!moved) return 0;
    if (work.n > WORK_CAP) return 0;
  }
}


// Depth-first search. rd/cd seed the first propagation. Returns true solved.
function search(g, p, work, depth, rd, cd) {
  if (work.n > WORK_CAP) return false;
  const st = propagate(g, p, work, rd, cd);
  if (st < 0) return false;
  if (st === 1) return true;
  if (work.n > WORK_CAP) return false;
  const { w, h, rows, cols } = p;
  // Probing is decisive on small grids and useless on large ones (a full
  // pass fixes almost nothing there for a huge cost), so only probe small.
  if (w * h <= 2500) {
    const pr = probe(g, p, work);
    if (pr === 1) return true;
    if (pr < 0) return false;
    if (work.n > WORK_CAP) return false;
  }
  const line = new Int8Array(Math.max(w, h));
  // Most constrained line: fewest consistent placements (cap 8: only a
  // line with a handful of placements is worth branching on whole).
  let best = null;
  for (let y = 0; y < h; y++) {
    getLine(g, w, h, true, y, line);
    if (lineUnknown(line, w) === 0) continue;
    const c = countPlace(line.subarray(0, w), rows[y], 8);
    if (c === 0) return false;
    if (!best || c < best.count) best = { isRow: true, idx: y, count: c };
    if (c === 2) break;
  }
  if (!best || best.count > 2) {
    for (let x = 0; x < w; x++) {
      getLine(g, w, h, false, x, line);
      if (lineUnknown(line, h) === 0) continue;
      const c = countPlace(line.subarray(0, h), cols[x], 8);
      if (c === 0) return false;
      if (!best || c < best.count) best = { isRow: false, idx: x, count: c };
      if (c === 2) break;
    }
  }
  if (!best) return false;
  // A line with very few placements: branch on the whole line.
  if (best.count <= 8) {
    const clue = best.isRow ? rows[best.idx] : cols[best.idx];
    const n = best.isRow ? w : h;
    getLine(g, w, h, best.isRow, best.idx, line);
    const places = enumPlace(line.subarray(0, n), clue, 8);
    if (!places || places.length === 0) return false;
    for (const starts of places) {
      const g2 = g.slice();
      const buf = new Int8Array(n).fill(E);
      for (let j = 0; j < starts.length; j++)
        for (let c = starts[j]; c < starts[j] + clue[j]; c++) buf[c] = F;
      putLine(g2, w, h, best.isRow, best.idx, buf);
      const rd2 = new Uint8Array(h), cd2 = new Uint8Array(w);
      if (best.isRow) { for (let x = 0; x < w; x++) cd2[x] = 1; }
      else { for (let y = 0; y < h; y++) rd2[y] = 1; }
      if (search(g2, p, work, depth + 1, rd2, cd2)) { g.set(g2); return true; }
      if (work.n > WORK_CAP) return false;
    }
    return false;
  }
  // Otherwise branch on one cell of the line with the fewest unknowns:
  // the cell whose placement split is most balanced, so the branch halves
  // that line's placements. One line's marginals only: cheap per node.
  let bi = -1, bIsRow = true, bUnk = Infinity;
  for (let y = 0; y < h; y++) {
    getLine(g, w, h, true, y, line);
    const u = lineUnknown(line, w);
    if (u > 0 && u < bUnk) { bUnk = u; bi = y; bIsRow = true; }
  }
  for (let x = 0; x < w; x++) {
    getLine(g, w, h, false, x, line);
    const u = lineUnknown(line, h);
    if (u > 0 && u < bUnk) { bUnk = u; bi = x; bIsRow = false; }
  }
  if (bi < 0) return false;
  const clue = bIsRow ? rows[bi] : cols[bi];
  const n = bIsRow ? w : h;
  getLine(g, w, h, bIsRow, bi, line);
  const m = lineMarginals(line.subarray(0, n), clue);
  if (!m) return false;
  let cell = -1, bestBal = -1, cellFill = 0;
  for (let i = 0; i < n; i++) {
    if (line[i] !== U) continue;
    const tot = m.fill[i] + m.empty[i];
    if (tot <= 0) continue;
    const bal = Math.min(m.fill[i], m.empty[i]) / tot; // 0.5 = even split
    if (bal > bestBal) { bestBal = bal; cell = i; cellFill = m.fill[i]; }
  }
  if (cell < 0) return false;
  const pos = bIsRow ? bi * w + cell : cell * w + bi;
  const first = cellFill >= (m.fill[cell] + m.empty[cell]) / 2 ? F : E;
  for (const v of [first, 3 - first]) {
    const t = trial(g, p, work, pos, v);
    if (t.status === 1) { g.set(t.grid); return true; }
    if (t.status === 0) {
      const rd2 = new Uint8Array(h), cd2 = new Uint8Array(w);
      if (search(t.grid, p, work, depth + 1, rd2, cd2)) { g.set(t.grid); return true; }
    }
    if (work.n > WORK_CAP) return false;
  }
  return false;
}

// Closest valid placement of a line to real values v (maximises the sum
// of (2v-1) over filled cells): the row/column projection for RRR.
function projectLine(v, clue) {
  const L = v.length, k = clue.length;
  const W = L + 1;
  const NEG = -1e18;
  const dp = new Float64Array((k + 1) * W).fill(NEG);
  const bp = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) dp[i] = 0;
  const pref = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + (2 * v[i] - 1);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], row = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let best = NEG, choice = 0;
      if (dp[row + i - 1] > NEG / 2) { best = dp[row + i - 1]; choice = 0; }
      const s = i - len;
      if (s >= 0) {
        let base = NEG;
        if (j === 1) base = dp[s];
        else if (s >= 1) base = dp[prev + s - 1];
        if (base > NEG / 2) {
          const sc = base + (pref[i] - pref[s]);
          if (sc > best) { best = sc; choice = 1; }
        }
      }
      dp[row + i] = best;
      bp[row + i] = choice;
    }
  }
  const out = new Int8Array(L);
  let j = k, i = L;
  while (j > 0 && i > 0) {
    if (bp[j * W + i] === 1) {
      const len = clue[j - 1];
      for (let c = i - len; c < i; c++) out[c] = 1;
      i = i - len - 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

// Check a 0/1 grid against every clue.
function verifyGrid(g, p) {
  const { w, h, rows, cols } = p;
  const cl = (arr) => {
    const o = []; let r = 0;
    for (const c of arr) { if (c === 1) r++; else if (r) { o.push(r); r = 0; } }
    if (r) o.push(r);
    return o;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++)
    if (!eq(cl(g.subarray(y * w, (y + 1) * w)), rows[y])) return false;
  for (let x = 0; x < w; x++) {
    const col = new Int8Array(h);
    for (let y = 0; y < h; y++) col[y] = g[y * w + x];
    if (!eq(cl(col), cols[x])) return false;
  }
  return true;
}

// Divide and Concur (RRR) solver: iterate row/column projections with a
// reflection step. Deterministic (fixed start, fixed iterations).
// Returns a solved Int8Array grid (0/1) or null.
function rrrSolve(p, iters, beta) {
  const { w, h, rows, cols } = p;
  const N = w * h;
  const x = new Float64Array(N).fill(0.5);
  const pa = new Float64Array(N), r = new Float64Array(N), pb = new Float64Array(N);
  const v = new Float64Array(Math.max(w, h));
  const grid = new Int8Array(N);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < h; y++) {
      for (let xx = 0; xx < w; xx++) v[xx] = x[y * w + xx];
      const pr = projectLine(v.subarray(0, w), rows[y]);
      for (let xx = 0; xx < w; xx++) pa[y * w + xx] = pr[xx];
    }
    for (let i = 0; i < N; i++) r[i] = 2 * pa[i] - x[i];
    for (let xx = 0; xx < w; xx++) {
      for (let y = 0; y < h; y++) v[y] = r[y * w + xx];
      const pr = projectLine(v.subarray(0, h), cols[xx]);
      for (let y = 0; y < h; y++) pb[y * w + xx] = pr[y];
    }
    let maxd = 0;
    for (let i = 0; i < N; i++) {
      const d = beta * (pb[i] - pa[i]);
      x[i] += d;
      const a = Math.abs(d);
      if (a > maxd) maxd = a;
    }
    // PA is row-valid by construction; if it is column-valid too, it is a solution.
    for (let i = 0; i < N; i++) grid[i] = pa[i] > 0.5 ? 1 : 0;
    if (verifyGrid(grid, p)) return grid;
    for (let i = 0; i < N; i++) grid[i] = pb[i] > 0.5 ? 1 : 0;
    if (verifyGrid(grid, p)) return grid;
    if (maxd < 1e-12) break;
  }
  return null;
}

function solvePuzzle(p) {
  const g = new Int8Array(p.w * p.h);
  const work = { n: 0 };
  const cells = p.w * p.h;
  // Wall budget: the whole set shares 60s. Medium grids need a big cap
  // (they solve); large grids do not solve with DFS, so fail fast and
  // keep the total wall inside budget.
  WORK_CAP = cells > 2500 ? 25000 : 600000;
  // Large grids: one cheap Divide-and-Concur lottery ticket first.
  if (cells > 2500) {
    const r = rrrSolve(p, 300, 0.5);
    if (r) {
      for (let i = 0; i < g.length; i++) g[i] = r[i] === 1 ? F : E;
      return { grid: g, solved: true, work: work.n };
    }
  }
  const rd = new Uint8Array(p.h).fill(1), cd = new Uint8Array(p.w).fill(1);
  const ok = search(g, p, work, 0, rd, cd);
  return { grid: g, solved: ok, work: work.n };
}

for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(p);
  const out = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
