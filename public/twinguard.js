// TwinGuard browser simulation & 4-layer trust engine (mirrors Python implementation)

const MINUTES_PER_DAY = 1440;

const SENSOR_SPECS = {
  "F-SRC": { zone: "Z0", kind: "flow", unit: "L/min", noise: 7.0, x: 95, y: 145, neighbors: ["F-Z1-IN", "F-Z2-IN", "P-SRC", "L-T1"] },
  "P-SRC": { zone: "Z0", kind: "pressure", unit: "bar", noise: 0.025, x: 95, y: 205, neighbors: ["F-SRC", "P-T1", "P-Z1-A", "P-Z2-A"] },
  "L-T1": { zone: "Z0", kind: "tank_level", unit: "%", noise: 0.12, x: 45, y: 80, neighbors: ["F-SRC", "P-SRC", "P-T1"] },
  "P-T1": { zone: "Z0", kind: "pressure", unit: "bar", noise: 0.025, x: 95, y: 80, neighbors: ["P-SRC", "L-T1", "P-Z1-A"] },

  "F-Z1-IN": { zone: "Z1", kind: "flow", unit: "L/min", noise: 4.0, x: 225, y: 105, neighbors: ["F-SRC", "F-Z1-OUT", "F-Z1-C1", "F-Z1-C2", "P-Z1-A"] },
  "P-Z1-A": { zone: "Z1", kind: "pressure", unit: "bar", noise: 0.025, x: 225, y: 45, neighbors: ["P-SRC", "P-T1", "P-Z1-B", "F-Z1-IN"] },
  "F-Z1-C1": { zone: "Z1", kind: "flow", unit: "L/min", noise: 1.5, x: 345, y: 40, neighbors: ["F-Z1-IN", "F-Z1-C2", "P-Z1-A"] },
  "F-Z1-C2": { zone: "Z1", kind: "flow", unit: "L/min", noise: 1.2, x: 345, y: 95, neighbors: ["F-Z1-IN", "F-Z1-C1", "P-Z1-B"] },
  "F-Z1-OUT": { zone: "Z1", kind: "flow", unit: "L/min", noise: 2.2, x: 345, y: 145, neighbors: ["F-Z1-IN", "F-Z3-IN", "P-Z1-B"] },
  "P-Z1-B": { zone: "Z1", kind: "pressure", unit: "bar", noise: 0.025, x: 345, y: 195, neighbors: ["P-Z1-A", "P-Z3-A", "F-Z1-OUT"] },

  "F-Z2-IN": { zone: "Z2", kind: "flow", unit: "L/min", noise: 3.0, x: 225, y: 235, neighbors: ["F-SRC", "F-Z2-C1", "F-Z2-C2", "P-Z2-A"] },
  "P-Z2-A": { zone: "Z2", kind: "pressure", unit: "bar", noise: 0.025, x: 225, y: 290, neighbors: ["P-SRC", "P-Z2-B", "F-Z2-IN"] },
  "F-Z2-C1": { zone: "Z2", kind: "flow", unit: "L/min", noise: 1.8, x: 345, y: 240, neighbors: ["F-Z2-IN", "F-Z2-C2", "P-Z2-A"] },
  "F-Z2-C2": { zone: "Z2", kind: "flow", unit: "L/min", noise: 1.4, x: 345, y: 290, neighbors: ["F-Z2-IN", "F-Z2-C1", "P-Z2-B"] },
  "P-Z2-B": { zone: "Z2", kind: "pressure", unit: "bar", noise: 0.025, x: 455, y: 290, neighbors: ["P-Z2-A", "F-Z2-C2", "F-Z2-IN"] },

  "F-Z3-IN": { zone: "Z3", kind: "flow", unit: "L/min", noise: 2.2, x: 475, y: 145, neighbors: ["F-Z1-OUT", "F-Z3-C1", "F-Z3-C2", "P-Z3-A"] },
  "P-Z3-A": { zone: "Z3", kind: "pressure", unit: "bar", noise: 0.025, x: 475, y: 205, neighbors: ["P-Z1-B", "F-Z3-IN", "L-T2"] },
  "F-Z3-C1": { zone: "Z3", kind: "flow", unit: "L/min", noise: 1.3, x: 585, y: 90, neighbors: ["F-Z3-IN", "F-Z3-C2", "P-Z3-A"] },
  "F-Z3-C2": { zone: "Z3", kind: "flow", unit: "L/min", noise: 1.0, x: 585, y: 155, neighbors: ["F-Z3-IN", "F-Z3-C1", "L-T2"] },
  "L-T2": { zone: "Z3", kind: "tank_level", unit: "%", noise: 0.12, x: 585, y: 220, neighbors: ["F-Z3-IN", "P-Z3-A", "F-Z3-C2"] },
};

const PIPE_EDGES = [
  ["L-T1", "P-T1"], ["L-T1", "F-SRC"], ["P-T1", "P-SRC"], ["F-SRC", "P-SRC"],
  ["F-SRC", "F-Z1-IN"], ["F-SRC", "F-Z2-IN"], ["P-SRC", "P-Z1-A"], ["P-SRC", "P-Z2-A"],
  ["F-Z1-IN", "P-Z1-A"], ["F-Z1-IN", "F-Z1-C1"], ["F-Z1-IN", "F-Z1-C2"], ["F-Z1-IN", "F-Z1-OUT"],
  ["P-Z1-A", "P-Z1-B"], ["F-Z1-OUT", "P-Z1-B"], ["F-Z1-OUT", "F-Z3-IN"],
  ["F-Z2-IN", "P-Z2-A"], ["F-Z2-IN", "F-Z2-C1"], ["F-Z2-IN", "F-Z2-C2"],
  ["P-Z2-A", "P-Z2-B"], ["F-Z2-C2", "P-Z2-B"],
  ["P-Z1-B", "P-Z3-A"], ["F-Z3-IN", "P-Z3-A"], ["F-Z3-IN", "F-Z3-C1"],
  ["F-Z3-IN", "F-Z3-C2"], ["F-Z3-C2", "L-T2"], ["P-Z3-A", "L-T2"],
];

const ZONE_BALANCES = {
  Z0: { inflows: ["F-SRC"], outflows: ["F-Z1-IN", "F-Z2-IN"], consumptions: [] },
  Z1: { inflows: ["F-Z1-IN"], outflows: ["F-Z1-OUT"], consumptions: ["F-Z1-C1", "F-Z1-C2"] },
  Z2: { inflows: ["F-Z2-IN"], outflows: [], consumptions: ["F-Z2-C1", "F-Z2-C2"] },
  Z3: { inflows: ["F-Z3-IN"], outflows: [], consumptions: ["F-Z3-C1", "F-Z3-C2"] },
};

const SENSOR_IDS = Object.keys(SENSOR_SPECS);

// Deterministic Mulberry32 PRNG + Box-Muller Gaussian
function createRng(seed) {
  let a = seed >>> 0;
  function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function normal(mean = 0, std = 1) {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    return mean + std * Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
  return { rand, normal };
}

function diurnalFactor(minute) {
  const m = ((minute % MINUTES_PER_DAY) + MINUTES_PER_DAY) % MINUTES_PER_DAY;
  const morning = 0.45 * Math.exp(-0.5 * Math.pow((m - 480) / 110, 2));
  const evening = 0.55 * Math.exp(-0.5 * Math.pow((m - 1140) / 135, 2));
  const night = -0.32 * Math.exp(-0.5 * Math.pow((m - 180) / 120, 2));
  return 0.95 + morning + evening + night;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 !== 0 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(arr.length, 1);
}

function std(arr) {
  if (arr.length < 2) return 0;
  const mu = mean(arr);
  return Math.sqrt(mean(arr.map((x) => Math.pow(x - mu, 2))));
}

function clip(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

class WaterSimulator {
  constructor(seed = 42) {
    this.rng = createRng(seed);
    const diurnals = Array.from({ length: MINUTES_PER_DAY }, (_, m) => diurnalFactor(m));
    const md = mean(diurnals);
    let acc = 0;
    const wave = diurnals.map((d) => {
      acc += md - d;
      return acc;
    });
    const wMean = mean(wave);
    const centered = wave.map((w) => w - wMean);
    const maxAmp = Math.max(...centered.map((w) => Math.abs(w)), 1e-6);
    this.tank1Curve = centered.map((w) => 72 + 11 * (w / maxAmp));
    this.tank2Curve = centered.map((w) => 68 + 13 * (w / maxAmp));
    this.tank1Off = 0;
    this.tank2Off = 0;
  }

  step(minute) {
    const dRes = diurnalFactor(minute);
    const dComm = diurnalFactor(minute - 45);
    const j = (s) => 1 + this.rng.normal(0, s);

    const c11 = 180 * dRes * j(0.005);
    const c12 = 140 * dRes * j(0.005);
    const c21 = 220 * dComm * j(0.005);
    const c22 = 160 * dRes * j(0.005);
    const c31 = 150 * dRes * j(0.005);
    const c32 = 110 * dComm * j(0.005);

    const leakZ3 = clip(0.015 + this.rng.normal(0, 0.002), 0.005, 0.026);
    const leakZ1 = clip(0.015 + this.rng.normal(0, 0.002), 0.005, 0.026);
    const leakZ2 = clip(0.015 + this.rng.normal(0, 0.002), 0.005, 0.026);
    const leakZ0 = clip(0.0105 + this.rng.normal(0, 0.0015), 0.003, 0.022);

    const fZ3In = (c31 + c32) / (1 - leakZ3);
    const fZ1Out = fZ3In / (1 - 0.004);
    const fZ1In = (fZ1Out + c11 + c12) / (1 - leakZ1);
    const fZ2In = (c21 + c22) / (1 - leakZ2);
    const fSrc = (fZ1In + fZ2In) / (1 - leakZ0);

    const idx = ((minute % MINUTES_PER_DAY) + MINUTES_PER_DAY) % MINUTES_PER_DAY;
    this.tank1Off = 0.92 * this.tank1Off + this.rng.normal(0, 0.04);
    this.tank2Off = 0.92 * this.tank2Off + this.rng.normal(0, 0.05);
    const tank1 = clip(this.tank1Curve[idx] + this.tank1Off, 45, 92);
    const tank2 = clip(this.tank2Curve[idx] + this.tank2Off, 45, 92);

    const pSrc = 4.85 - 0.00035 * (fSrc - 1000);
    const pT1 = 4.55 + 0.012 * (tank1 - 72) - 0.0002 * (fSrc - 1000);
    const pZ1A = pSrc - 0.35 - 0.00045 * fZ1In;
    const pZ1B = pZ1A - 0.25 - 0.00040 * fZ1Out;
    const pZ2A = pSrc - 0.45 - 0.00055 * fZ2In;
    const pZ2B = pZ2A - 0.30 - 0.00050 * c22;
    const pZ3A = pZ1B - 0.30 - 0.00040 * fZ3In;

    const clean = {
      "F-SRC": fSrc, "P-SRC": pSrc, "L-T1": tank1, "P-T1": pT1,
      "F-Z1-IN": fZ1In, "F-Z1-OUT": fZ1Out, "F-Z1-C1": c11, "F-Z1-C2": c12, "P-Z1-A": pZ1A, "P-Z1-B": pZ1B,
      "F-Z2-IN": fZ2In, "F-Z2-C1": c21, "F-Z2-C2": c22, "P-Z2-A": pZ2A, "P-Z2-B": pZ2B,
      "F-Z3-IN": fZ3In, "F-Z3-C1": c31, "F-Z3-C2": c32, "P-Z3-A": pZ3A, "L-T2": tank2,
    };

    const obs = {};
    for (const sid of SENSOR_IDS) {
      obs[sid] = Math.max(0, clean[sid] + this.rng.normal(0, SENSOR_SPECS[sid].noise));
    }
    return obs;
  }
}

class TwinGuardSession {
  constructor() {
    this.fitBaseline();
    this.reset();
  }

  fitBaseline() {
    const baseSim = new WaterSimulator(42);
    const rows = [];
    for (let m = 0; m < MINUTES_PER_DAY; m++) rows.push(baseSim.step(m));
    this.baselineRows = rows;

    // Fit Statistical diff stds, Spatial pairwise models, Prediction diurnal curve
    this.diffStd = {};
    this.pairModels = {};
    this.spatialScale = {};
    this.spatialTol = {};
    this.seasonalCurve = {};
    this.predStd = {};

    for (const sid of SENSOR_IDS) {
      const vals = rows.map((r) => r[sid]);
      const diffs = [];
      for (let i = 1; i < vals.length; i++) diffs.push(vals[i] - vals[i - 1]);
      this.diffStd[sid] = Math.max(std(diffs), 1e-4);

      const scale = Math.max(mean(vals.map(Math.abs)), 1);
      this.spatialScale[sid] = scale;

      const models = [];
      for (const nb of SENSOR_SPECS[sid].neighbors) {
        const x = rows.map((r) => r[nb]);
        const xm = mean(x);
        const ym = mean(vals);
        const vx = mean(x.map((v) => Math.pow(v - xm, 2)));
        const cov = mean(x.map((v, i) => (v - xm) * (vals[i] - ym)));
        const a = vx > 1e-8 ? cov / (vx + 1e-4) : 0;
        const b = ym - a * xm;
        models.push({ nb, a, b });
      }
      this.pairModels[sid] = models;

      const errs = rows.map((r) => {
        const est = median(models.map((m) => m.a * r[m.nb] + m.b));
        return Math.abs(r[sid] - est) / scale;
      }).sort((a, b) => a - b);
      const p99 = errs[Math.floor(0.99 * errs.length)];
      this.spatialTol[sid] = Math.max(0.04, p99 * 1.35);

      // Circular smoothed 24h seasonal curve
      const pad = 7;
      const smooth = [];
      for (let i = 0; i < MINUTES_PER_DAY; i++) {
        let sum = 0;
        for (let k = -pad; k <= pad; k++) {
          sum += vals[(i + k + MINUTES_PER_DAY) % MINUTES_PER_DAY];
        }
        smooth.push(sum / (2 * pad + 1));
      }
      this.seasonalCurve[sid] = smooth;
      const resids = vals.map((v, i) => v - smooth[i]);
      this.predStd[sid] = Math.max(std(resids), 0.015 * scale, 1e-3);
    }
  }

  reset() {
    this.sim = new WaterSimulator(49);
    this.minute = MINUTES_PER_DAY + 480; // Day 2 08:00
    this.events = [];
    this.cleanHist = {};
    this.frozen = {};
    this.statHist = {};
    this.sPos = {};
    this.sNeg = {};
    this.ewma = {};
    this.sensorTrust = {};
    this.quarantined = {};
    this.streak = {};
    this.lastGood = {};
    this.gateState = "TRUSTED";
    this.activeFlagged = new Set();
    this.alerts = [];
    this.history = [];

    for (const sid of SENSOR_IDS) {
      this.statHist[sid] = [];
      this.sPos[sid] = 0;
      this.sNeg[sid] = 0;
      this.ewma[sid] = 0;
      this.sensorTrust[sid] = 1.0;
      this.quarantined[sid] = false;
      this.streak[sid] = 0;
    }

    this.advance(25);
  }

  affectedSensors(ev) {
    if (ev.type === "coordinated_fake") {
      const z = ZONE_BALANCES[ev.target] || ZONE_BALANCES[SENSOR_SPECS[ev.target].zone];
      const t = [...z.outflows, ...z.consumptions];
      return t.length ? t : [...z.inflows];
    }
    return [ev.target];
  }

  applyAttacks(m, clean) {
    this.cleanHist[m] = { ...clean };
    const out = { ...clean };
    this.events.forEach((ev, idx) => {
      if (m < ev.start || m >= ev.start + ev.duration) return;
      const elapsed = m - ev.start + 1;
      for (const sid of this.affectedSensors(ev)) {
        if (ev.type === "spike") out[sid] = Math.max(0, out[sid] * (1 + ev.magnitude));
        else if (ev.type === "slow_drift") out[sid] = Math.max(0, out[sid] * (1 + ev.driftRate * elapsed));
        else if (ev.type === "coordinated_fake") out[sid] = Math.max(0, out[sid] * (1 + ev.magnitude));
        else if (ev.type === "flatline") {
          const key = `${idx}:${sid}`;
          if (!(key in this.frozen)) {
            this.frozen[key] = this.cleanHist[m - 1]?.[sid] ?? out[sid];
          }
          out[sid] = this.frozen[key];
        } else if (ev.type === "replay") {
          const lagM = m - (ev.replayLag || 300);
          const lagIdx = ((lagM % MINUTES_PER_DAY) + MINUTES_PER_DAY) % MINUTES_PER_DAY;
          out[sid] = this.cleanHist[lagM]?.[sid] ?? this.baselineRows[lagIdx]?.[sid] ?? out[sid];
        }
      }
    });
    return out;
  }

  estimateSpatial(sid, reading) {
    return median(this.pairModels[sid].map((m) => m.a * reading[m.nb] + m.b));
  }

  stepOnce() {
    const m = this.minute;
    const clean = this.sim.step(m);
    const reading = this.applyAttacks(m, clean);

    // 1. Physics per zone
    const zonePhys = {};
    for (const [zid, spec] of Object.entries(ZONE_BALANCES)) {
      const inflow = spec.inflows.reduce((s, k) => s + reading[k], 0);
      const outCons = [...spec.outflows, ...spec.consumptions].reduce((s, k) => s + reading[k], 0);
      const denom = Math.max(inflow, outCons, 1e-6);
      const signedDiff = (inflow - outCons) / denom;
      const absDiff = Math.abs(signedDiff);
      const tol = signedDiff >= 0 ? 0.045 : 0.045 * 0.7;
      const score = absDiff <= tol ? 1.0 : clip(1 - (absDiff - tol) / (0.22 - tol), 0, 1);
      zonePhys[zid] = {
        score,
        reason: absDiff <= tol ? "Normal" : `Zone ${zid} mass balance violated by ${(absDiff * 100).toFixed(1)}% (inflow=${inflow.toFixed(1)}, out+cons=${outCons.toFixed(1)})`,
      };
    }

    const layerScores = {};
    const rawFused = {};

    for (const sid of SENSOR_IDS) {
      const val = reading[sid];

      // Layer 1: Statistical
      const hist = this.statHist[sid];
      const prior = hist.slice(-20);
      hist.push(val);
      if (hist.length > 21) hist.shift();

      let statRes = { score: 1.0, reason: "Normal" };
      if (prior.length >= 5) {
        const flatSlice = hist.slice(-6);
        const fStd = std(flatSlice);
        if (flatSlice.length >= 6 && fStd < 1e-4) {
          statRes = { score: 0.05, reason: `Flatline detected on ${sid} (std=${fStd.toFixed(5)} over 6 min)` };
        } else {
          const mp = mean(prior);
          const sp = Math.max(std(prior), this.diffStd[sid] * 1.5);
          const z = Math.abs(val - mp) / sp;
          const zScore = z <= 3.2 ? 1.0 : z >= 6.8 ? 0.0 : 1 - (z - 3.2) / 3.6;
          // Local dynamics outlier check matching IsolationForest sensitivity
          const d1 = Math.abs(val - prior[prior.length - 1]);
          const dev5 = Math.abs(val - mean(prior.slice(-5)));
          const dynZ = Math.max(d1 / (this.diffStd[sid] * 3.0), dev5 / (this.diffStd[sid] * 4.0));
          const ifScore = dynZ > 1.0 ? clip(1 - (dynZ - 1.0) / 1.4, 0, 1) : 1.0;
          const comb = clip(Math.min(zScore, 0.4 * zScore + 0.6 * ifScore), 0, 1);
          statRes = {
            score: comb,
            reason: comb < 0.8 ? `Statistical anomaly on ${sid} (z=${z.toFixed(2)}, dyn=${dynZ.toFixed(2)})` : "Normal",
          };
        }
      }

      // Layer 2: Spatial
      const expectedSp = this.estimateSpatial(sid, reading);
      const relErr = Math.abs(val - expectedSp) / this.spatialScale[sid];
      const tolSp = this.spatialTol[sid];
      const hardSp = Math.max(0.28, tolSp + 0.16);
      const spScore = relErr <= tolSp ? 1.0 : clip(1 - (relErr - tolSp) / (hardSp - tolSp), 0, 1);
      const spatRes = {
        score: spScore,
        expected: expectedSp,
        reason: relErr <= tolSp ? "Normal" : `Sensor ${sid} reads ${(relErr * 100).toFixed(1)}% ${val >= expectedSp ? "above" : "below"} neighbor estimate (actual=${val.toFixed(2)}, expected=${expectedSp.toFixed(2)})`,
      };

      // Layer 3: Physics
      const zonesForSensor = Object.entries(ZONE_BALANCES)
        .filter(([, z]) => [...z.inflows, ...z.outflows, ...z.consumptions].includes(sid))
        .map(([zid]) => zonePhys[zid]);
      const physRes = zonesForSensor.length
        ? zonesForSensor.reduce((a, b) => (a.score <= b.score ? a : b))
        : { score: 1.0, reason: "Normal" };

      // Layer 4: Prediction (Diurnal baseline + CUSUM + EWMA)
      const pred = this.seasonalCurve[sid][m % MINUTES_PER_DAY];
      const zRes = (val - pred) / this.predStd[sid];
      this.sPos[sid] = Math.min(16, Math.max(0, this.sPos[sid] + zRes - 0.65));
      this.sNeg[sid] = Math.min(16, Math.max(0, this.sNeg[sid] - zRes - 0.65));
      const cusum = Math.max(this.sPos[sid], this.sNeg[sid]);
      this.ewma[sid] = 0.25 * Math.abs(zRes) + 0.75 * this.ewma[sid];
      const cScore = cusum <= 3.0 ? 1.0 : clip(1 - (cusum - 3.0) / 7.0, 0, 1);
      const eScore = this.ewma[sid] <= 2.4 ? 1.0 : clip(1 - (this.ewma[sid] - 2.4) / 3.5, 0, 1);
      const pScore = Math.min(cScore, eScore);
      const relDev = ((val - pred) / Math.max(Math.abs(pred), 1e-6)) * 100;
      const predRes = {
        score: pScore,
        reason: pScore < 0.8 ? `Prediction drift/residual on ${sid} (CUSUM=${cusum.toFixed(1)}, residual=${relDev >= 0 ? "+" : ""}${relDev.toFixed(1)}% vs forecast ${pred.toFixed(2)})` : "Normal",
      };

      layerScores[sid] = { statistical: statRes, spatial: spatRes, physics: physRes, prediction: predRes };

      // Weighted fusion + severe layer pull
      const weighted = 0.25 * (statRes.score + spScore + physRes.score + pScore);
      const worst = Math.min(statRes.score, spScore, physRes.score, pScore);
      let fused = weighted;
      if (worst < 0.25) fused = clip(0.60 * weighted + 0.40 * worst, 0, 1);
      else if (worst < 0.45) fused = clip(0.75 * weighted + 0.25 * worst, 0, 1);
      rawFused[sid] = fused;

      // Trust EMA + 8-step recovery hysteresis
      const prev = this.sensorTrust[sid];
      const alpha = 0.35;
      if (this.quarantined[sid]) {
        if (fused >= 0.85) {
          this.streak[sid] += 1;
          if (this.streak[sid] >= 8) {
            this.quarantined[sid] = false;
            this.sensorTrust[sid] = clip(alpha * fused + (1 - alpha) * prev, 0, 1);
          } else {
            this.sensorTrust[sid] = Math.min(prev + 0.01, 0.70);
          }
        } else {
          this.streak[sid] = 0;
          this.sensorTrust[sid] = clip(alpha * fused + (1 - alpha) * prev, 0, 1);
        }
      } else {
        const sm = clip(alpha * fused + (1 - alpha) * prev, 0, 1);
        this.sensorTrust[sid] = sm;
        if (sm < 0.72) {
          this.quarantined[sid] = true;
          this.streak[sid] = 0;
        }
      }
    }

    const sortedTrusts = Object.values(this.sensorTrust).sort((a, b) => a - b);
    const globalTrust = clip(
      0.40 * mean(sortedTrusts) + 0.35 * sortedTrusts[0] + 0.25 * mean(sortedTrusts.slice(0, 3)),
      0,
      1
    );

    const newState = globalTrust > 0.80 ? "TRUSTED" : globalTrust >= 0.50 ? "DEGRADED" : "UNTRUSTED";
    const transitioned = newState !== this.gateState;
    this.gateState = newState;

    let qList = SENSOR_IDS.filter((s) => this.quarantined[s]);
    const effective = {};
    let autoAllowed = true;
    let actionSummary = "Normal operation: automated twin decisions allowed.";

    if (newState === "TRUSTED") {
      for (const s of SENSOR_IDS) {
        effective[s] = reading[s];
        this.lastGood[s] = reading[s];
      }
    } else if (newState === "DEGRADED") {
      const susp = new Set([...qList, ...SENSOR_IDS.filter((s) => this.sensorTrust[s] < 0.80)]);
      qList = [...susp].sort();
      for (const s of SENSOR_IDS) {
        if (susp.has(s)) {
          effective[s] = this.estimateSpatial(s, reading);
        } else {
          effective[s] = reading[s];
          this.lastGood[s] = reading[s];
        }
      }
      actionSummary = `DEGRADED: Quarantined ${qList.length} sensor(s) (${qList.join(", ")}); substituted neighbor estimates and flagged for review.`;
    } else {
      autoAllowed = false;
      for (const s of SENSOR_IDS) effective[s] = this.lastGood[s] ?? reading[s];
      actionSummary = "UNTRUSTED: Automated decisions BLOCKED; fell back to last-known-good state and escalated alert.";
    }

    // Explainer alert emission
    const qSet = new Set(qList);
    const newlyFlagged = qList.filter((s) => !this.activeFlagged.has(s));
    const cleared = [...this.activeFlagged].filter((s) => !qSet.has(s));
    this.activeFlagged = qSet;

    if (transitioned || newlyFlagged.length > 0 || (cleared.length > 0 && newState === "TRUSTED")) {
      const suspList = [...new Set([...qList, ...SENSOR_IDS.filter((s) => this.sensorTrust[s] < 0.80)])].sort();
      const snippets = [];
      const layersTrig = new Set();
      const zonesTrig = new Set();
      for (const s of suspList) {
        zonesTrig.add(SENSOR_SPECS[s].zone);
        const bad = Object.entries(layerScores[s])
          .filter(([, r]) => r.score < 0.78)
          .sort((a, b) => a[1].score - b[1].score);
        for (const [ln, r] of bad) {
          layersTrig.add(ln);
          if (r.reason !== "Normal" && !snippets.includes(`[${ln}] ${r.reason}`)) {
            snippets.push(`[${ln}] ${r.reason}`);
          }
        }
      }
      const severity = newState === "UNTRUSTED" ? "CRITICAL" : newState === "DEGRADED" || newlyFlagged.length ? "WARNING" : "INFO";
      const details =
        transitioned && newState === "TRUSTED"
          ? `Recovered to TRUSTED (global trust=${globalTrust.toFixed(2)}); all sensors consistent.`
          : snippets.length
          ? snippets.slice(0, 3).join("; ")
          : `Global trust=${globalTrust.toFixed(2)}.`;

      this.alerts.unshift({
        minute: m,
        time: formatTime(m),
        severity,
        state: newState,
        sensors: suspList,
        zones: [...zonesTrig].sort(),
        layers: [...layersTrig].sort(),
        details,
        action: actionSummary,
      });
      if (this.alerts.length > 40) this.alerts.pop();
    }

    this.lastSnap = {
      minute: m,
      globalTrust,
      state: newState,
      autoAllowed,
      quarantined: qList,
      actionSummary,
      reading,
      effective,
      sensorTrust: { ...this.sensorTrust },
      layerScores,
    };

    this.history.push({ minute: m, time: formatTime(m), trust: globalTrust, state: newState });
    if (this.history.length > 140) this.history.shift();
    this.minute += 1;
  }

  advance(n) {
    for (let i = 0; i < n; i++) this.stepOnce();
  }

  inject(type, target, steps = 16) {
    const m = this.minute;
    if (type === "spike") this.events.push({ type, target, start: m, duration: 15, magnitude: 0.45 });
    else if (type === "slow_drift") this.events.push({ type, target, start: m, duration: 28, driftRate: 0.012 });
    else if (type === "coordinated_fake") this.events.push({ type, target, start: m, duration: 18, magnitude: 0.28 });
    else if (type === "flatline") this.events.push({ type, target, start: m, duration: 18 });
    else if (type === "replay") this.events.push({ type, target, start: m, duration: 18, replayLag: 300 });
    this.advance(steps);
  }
}

function formatTime(minute) {
  const day = Math.floor(minute / MINUTES_PER_DAY) + 1;
  const md = ((minute % MINUTES_PER_DAY) + MINUTES_PER_DAY) % MINUTES_PER_DAY;
  const hh = String(Math.floor(md / 60)).padStart(2, "0");
  const mm = String(md % 60).padStart(2, "0");
  return `Day ${day} ${hh}:${mm}`;
}

// ---------- UI Rendering ----------
const session = new TwinGuardSession();
let autoPlayTimer = null;

function renderTrustChart() {
  const svg = document.getElementById("trust-chart");
  const W = 640, H = 260, padL = 44, padR = 16, padT = 18, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const hist = session.history;
  const n = Math.max(hist.length - 1, 1);

  const yPos = (v) => padT + (1 - clip(v, 0, 1.02) / 1.02) * plotH;
  const xPos = (i) => padL + (i / n) * plotW;

  const pts = hist.map((d, i) => `${xPos(i).toFixed(1)},${yPos(d.trust).toFixed(1)}`).join(" ");
  const y80 = yPos(0.80).toFixed(1);
  const y50 = yPos(0.50).toFixed(1);

  const circles = hist.map((d, i) => {
    const c = d.trust > 0.80 ? "#4ade80" : d.trust >= 0.50 ? "#fbbf24" : "#f87171";
    return `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(d.trust).toFixed(1)}" r="2.8" fill="${c}"><title>${d.time} | Trust: ${d.trust.toFixed(3)} (${d.state})</title></circle>`;
  }).join("");

  svg.innerHTML = `
    <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#0e1628" rx="6"/>
    <line x1="${padL}" y1="${y80}" x2="${W - padR}" y2="${y80}" stroke="#f59e0b" stroke-dasharray="5,4" stroke-width="1.3"/>
    <text x="${W - padR - 4}" y="${Number(y80) - 5}" text-anchor="end" fill="#fbbf24" font-size="10">Trusted Threshold (0.80)</text>
    <line x1="${padL}" y1="${y50}" x2="${W - padR}" y2="${y50}" stroke="#ef4444" stroke-dasharray="5,4" stroke-width="1.3"/>
    <text x="${W - padR - 4}" y="${Number(y50) - 5}" text-anchor="end" fill="#f87171" font-size="10">Untrusted Threshold (0.50)</text>
    <text x="8" y="${padT + 10}" fill="#93a4c3" font-size="10">1.0</text>
    <text x="8" y="${y50}" fill="#93a4c3" font-size="10">0.5</text>
    <text x="8" y="${H - padB}" fill="#93a4c3" font-size="10">0.0</text>
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${pts}"/>
    ${circles}
    <text x="${padL}" y="${H - 8}" fill="#93a4c3" font-size="10">${hist[0]?.time || ""}</text>
    <text x="${W - padR}" y="${H - 8}" text-anchor="end" fill="#93a4c3" font-size="10">${hist[hist.length - 1]?.time || ""}</text>
  `;
}

function renderTopology() {
  const svg = document.getElementById("topology-map");
  const snap = session.lastSnap;
  const selected = document.getElementById("sensor-select").value;

  const edges = PIPE_EDGES.map(([u, v]) => {
    const a = SENSOR_SPECS[u], b = SENSOR_SPECS[v];
    return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#334872" stroke-width="2"/>`;
  }).join("");

  const zoneLabels = `
    <text x="40" y="22" fill="#93a4c3" font-size="11" font-weight="600">Z0: Source & Tank</text>
    <text x="225" y="20" fill="#93a4c3" font-size="11" font-weight="600">Z1: Residential</text>
    <text x="225" y="325" fill="#93a4c3" font-size="11" font-weight="600">Z2: Commercial</text>
    <text x="485" y="22" fill="#93a4c3" font-size="11" font-weight="600">Z3: Industrial & Tank</text>
  `;

  const nodes = SENSOR_IDS.map((sid) => {
    const spec = SENSOR_SPECS[sid];
    const t = snap.sensorTrust[sid];
    const isQ = snap.quarantined.includes(sid);
    const fill = t < 0.50 ? "#ef4444" : (isQ || t < 0.80) ? "#f59e0b" : "#16a34a";
    const stroke = sid === selected ? "#38bdf8" : "#ffffff";
    const sw = sid === selected ? 3 : 1.5;
    return `
      <g class="topo-node" data-sid="${sid}" style="cursor:pointer">
        <circle cx="${spec.x}" cy="${spec.y}" r="11" fill="${fill}" stroke="${stroke}" stroke-width="${sw}">
          <title>${sid} (${spec.zone} • ${spec.kind}) | Trust: ${t.toFixed(3)} | Raw: ${snap.reading[sid].toFixed(2)} ${spec.unit} | Twin: ${snap.effective[sid].toFixed(2)} ${spec.unit}</title>
        </circle>
        <text x="${spec.x}" y="${spec.y - 15}" text-anchor="middle" fill="#e6edf7" font-size="9.5" font-weight="600">${sid}</text>
      </g>
    `;
  }).join("");

  svg.innerHTML = `<rect x="0" y="0" width="640" height="335" fill="#0e1628" rx="8"/>${zoneLabels}${edges}${nodes}`;

  svg.querySelectorAll(".topo-node").forEach((el) => {
    el.addEventListener("click", () => {
      document.getElementById("sensor-select").value = el.dataset.sid;
      renderTopology();
    });
  });
}

function renderAll() {
  const snap = session.lastSnap;

  // KPIs & Banner
  const badgeEl = document.getElementById("kpi-state");
  badgeEl.className = `badge badge-${snap.state}`;
  badgeEl.textContent = snap.state;

  document.getElementById("kpi-trust").textContent = snap.globalTrust.toFixed(3);
  const autoEl = document.getElementById("kpi-auto");
  autoEl.textContent = snap.autoAllowed ? "ALLOWED" : "BLOCKED";
  autoEl.style.color = snap.autoAllowed ? "#4ade80" : "#f87171";
  document.getElementById("kpi-quarantined").textContent = String(snap.quarantined.length);

  const banner = document.getElementById("status-banner");
  banner.className = `status-banner banner-${snap.state}`;
  banner.innerHTML = `<strong>Twin Status (${formatTime(snap.minute)}):</strong> ${snap.actionSummary}`;

  // 4-Layer health cards
  for (const [lname, idPrefix] of [
    ["statistical", "l1"],
    ["spatial", "l2"],
    ["physics", "l3"],
    ["prediction", "l4"],
  ]) {
    const minScore = Math.min(...SENSOR_IDS.map((s) => snap.layerScores[s][lname].score));
    document.getElementById(`${idPrefix}-score`).textContent = minScore.toFixed(2);
    const bar = document.getElementById(`${idPrefix}-bar`);
    bar.style.width = `${(minScore * 100).toFixed(0)}%`;
    bar.style.background = minScore >= 0.8 ? "#16a34a" : minScore >= 0.5 ? "#f59e0b" : "#ef4444";
  }

  renderTrustChart();
  renderTopology();

  // Sensor Table
  const tbody = document.getElementById("sensor-tbody");
  tbody.innerHTML = SENSOR_IDS.map((sid) => {
    const spec = SENSOR_SPECS[sid];
    const t = snap.sensorTrust[sid];
    const isQ = snap.quarantined.includes(sid);
    const ls = snap.layerScores[sid];
    return `
      <tr class="${isQ ? "row-quarantined" : ""}">
        <td><strong>${sid}</strong></td>
        <td>${spec.zone}</td>
        <td>${t.toFixed(3)}</td>
        <td class="${isQ ? "pill-q" : "pill-ok"}">${isQ ? "QUARANTINED" : "OK"}</td>
        <td>${snap.reading[sid].toFixed(2)}</td>
        <td>${snap.effective[sid].toFixed(2)}</td>
        <td>${ls.statistical.score.toFixed(2)}</td>
        <td>${ls.spatial.score.toFixed(2)}</td>
        <td>${ls.physics.score.toFixed(2)}</td>
        <td>${ls.prediction.score.toFixed(2)}</td>
      </tr>
    `;
  }).join("");

  // Alert Feed
  const alertBox = document.getElementById("alert-feed");
  if (!session.alerts.length) {
    alertBox.innerHTML = `<div class="alert-item alert-INFO"><div class="alert-meta">All 20 sensors healthy</div>No manipulation alerts raised. Telemetry matches network physics.</div>`;
  } else {
    alertBox.innerHTML = session.alerts.slice(0, 18).map((a) => `
      <div class="alert-item alert-${a.severity}">
        <div class="alert-meta">${a.time} • [${a.severity}] ${a.state} • Sensors: ${a.sensors.join(", ") || "NONE"} (${a.layers.join(", ") || "none"})</div>
        <div>${a.details}</div>
        <div style="color:#93a4c3;margin-top:3px;"><strong>Action:</strong> ${a.action}</div>
      </div>
    `).join("");
  }
}

async function loadBenchmark() {
  try {
    const resp = await fetch("/results.csv");
    const text = await resp.text();
    const lines = text.trim().split(/\r?\n/);
    const headers = lines[0].split(",");
    const rows = lines.slice(1).map((ln) => {
      const cols = ln.split(",");
      const obj = {};
      headers.forEach((h, i) => (obj[h] = cols[i]));
      return obj;
    });

    const tbody = document.getElementById("bench-tbody");
    tbody.innerHTML = rows.map((r) => `
      <tr>
        <td><strong>${r.attack_type}</strong></td>
        <td>${r.scenarios}</td>
        <td>${(Number(r.detection_rate) * 100).toFixed(0)}%</td>
        <td>${(Number(r.false_positive_rate) * 100).toFixed(2)}%</td>
        <td>${r.mean_detection_delay_min} min</td>
        <td>${(Number(r.static_baseline_detection_rate) * 100).toFixed(0)}%</td>
      </tr>
    `).join("");

    // SVG Bar Chart
    const perType = rows.filter((r) => r.attack_type !== "OVERALL");
    const svg = document.getElementById("bench-chart");
    const W = 720, H = 260, padL = 48, padB = 38, padT = 22, plotH = H - padT - padB;
    const grpW = (W - padL - 20) / perType.length;

    const bars = perType.map((r, i) => {
      const x0 = padL + i * grpW + 18;
      const tgH = Number(r.detection_rate) * plotH;
      const stH = Number(r.static_baseline_detection_rate) * plotH;
      return `
        <rect x="${x0}" y="${padT + plotH - tgH}" width="32" height="${tgH}" fill="#16a34a" rx="4"/>
        <text x="${x0 + 16}" y="${padT + plotH - tgH - 5}" text-anchor="middle" fill="#4ade80" font-size="10">${(Number(r.detection_rate) * 100).toFixed(0)}%</text>
        <rect x="${x0 + 38}" y="${padT + plotH - stH}" width="32" height="${stH}" fill="#64748b" rx="4"/>
        <text x="${x0 + 54}" y="${padT + plotH - stH - 5}" text-anchor="middle" fill="#cbd5e1" font-size="10">${(Number(r.static_baseline_detection_rate) * 100).toFixed(0)}%</text>
        <text x="${x0 + 35}" y="${H - 14}" text-anchor="middle" fill="#e6edf7" font-size="11">${r.attack_type}</text>
      `;
    }).join("");

    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="${H}" fill="#0e1628" rx="8"/>
      <text x="${W - 16}" y="18" text-anchor="end" fill="#4ade80" font-size="11">■ TwinGuard (100%)</text>
      <text x="${W - 140}" y="18" text-anchor="end" fill="#94a3b8" font-size="11">■ Static 3σ Baseline (28%)</text>
      ${bars}
    `;
  } catch (err) {
    console.error("Failed to load results.csv", err);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const sel = document.getElementById("sensor-select");
  SENSOR_IDS.forEach((sid) => {
    const opt = document.createElement("option");
    opt.value = sid;
    opt.textContent = `${sid} (${SENSOR_SPECS[sid].zone} • ${SENSOR_SPECS[sid].kind})`;
    if (sid === "P-Z2-B") opt.selected = true;
    sel.appendChild(opt);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  const targetSensor = () => document.getElementById("sensor-select").value;
  const targetZone = () => document.getElementById("zone-select").value;

  document.getElementById("btn-spike").addEventListener("click", () => { session.inject("spike", targetSensor(), 14); renderAll(); });
  document.getElementById("btn-drift").addEventListener("click", () => { session.inject("slow_drift", targetSensor(), 20); renderAll(); });
  document.getElementById("btn-coord").addEventListener("click", () => { session.inject("coordinated_fake", targetZone(), 18); renderAll(); });
  document.getElementById("btn-flatline").addEventListener("click", () => { session.inject("flatline", targetSensor(), 16); renderAll(); });
  document.getElementById("btn-replay").addEventListener("click", () => { session.inject("replay", targetSensor(), 16); renderAll(); });
  document.getElementById("btn-recover").addEventListener("click", () => { session.advance(12); renderAll(); });

  document.getElementById("btn-guided").addEventListener("click", () => {
    session.reset();
    session.inject("slow_drift", "P-Z2-B", 20);
    session.advance(16);
    session.inject("coordinated_fake", "Z2", 16);
    session.advance(16);
    renderAll();
  });

  const playBtn = document.getElementById("btn-play");
  playBtn.addEventListener("click", () => {
    if (autoPlayTimer) {
      clearInterval(autoPlayTimer);
      autoPlayTimer = null;
      playBtn.textContent = "Auto-Stream: OFF";
    } else {
      playBtn.textContent = "Auto-Stream: ON (1 min/sec)";
      autoPlayTimer = setInterval(() => {
        session.advance(1);
        renderAll();
      }, 900);
    }
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    if (autoPlayTimer) {
      clearInterval(autoPlayTimer);
      autoPlayTimer = null;
      playBtn.textContent = "Auto-Stream: OFF";
    }
    session.reset();
    renderAll();
  });

  renderAll();
  loadBenchmark();
});
