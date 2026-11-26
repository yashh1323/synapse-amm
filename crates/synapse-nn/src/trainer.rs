//! Deterministic dataset synthesizer and mini-batch SGD trainer for `QuantizedMlp`.

use crate::model::{H1_DIM, H2_DIM, INPUT_DIM, OUTPUT_DIM, QuantizedMlp, Regime, SCALE};

const SEED: u64 = 0x5359_4E41_5053_4531;

/// Training and held-out evaluation statistics reported after quantization.
#[derive(Debug, Clone, Copy)]
pub struct TrainingMetrics {
    pub train_samples: usize,
    pub test_samples: usize,
    pub float_test_accuracy: f64,
    pub quantized_test_accuracy: f64,
    pub per_class_accuracy: [f64; OUTPUT_DIM],
}

/// Complete result of deterministic training and quantization.
#[derive(Debug, Clone)]
pub struct TrainedArtifact {
    pub model: QuantizedMlp,
    pub metrics: TrainingMetrics,
    pub dataset: Vec<([i64; INPUT_DIM], Regime)>,
}

struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    fn from_seed(seed: u64) -> Self {
        let mut x = seed;
        let mut splitmix = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn normal(&mut self, mean: f64, std_dev: f64) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let z0 = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        mean + std_dev * z0
    }
}

struct FloatMlp {
    w1: [[f64; INPUT_DIM]; H1_DIM],
    b1: [f64; H1_DIM],
    w2: [[f64; H1_DIM]; H2_DIM],
    b2: [f64; H2_DIM],
    w3: [[f64; H2_DIM]; OUTPUT_DIM],
    b3: [f64; OUTPUT_DIM],
}

struct Velocity {
    w1: [[f64; INPUT_DIM]; H1_DIM],
    b1: [f64; H1_DIM],
    w2: [[f64; H1_DIM]; H2_DIM],
    b2: [f64; H2_DIM],
    w3: [[f64; H2_DIM]; OUTPUT_DIM],
    b3: [f64; OUTPUT_DIM],
}

impl Default for Velocity {
    fn default() -> Self {
        Self {
            w1: [[0.0; INPUT_DIM]; H1_DIM],
            b1: [0.0; H1_DIM],
            w2: [[0.0; H1_DIM]; H2_DIM],
            b2: [0.0; H2_DIM],
            w3: [[0.0; H2_DIM]; OUTPUT_DIM],
            b3: [0.0; OUTPUT_DIM],
        }
    }
}

impl FloatMlp {
    fn init(rng: &mut Xoshiro256StarStar) -> Self {
        let mut w1 = [[0.0; INPUT_DIM]; H1_DIM];
        let std1 = (2.0 / INPUT_DIM as f64).sqrt();
        for row in &mut w1 {
            for cell in row {
                *cell = rng.normal(0.0, std1);
            }
        }
        let mut w2 = [[0.0; H1_DIM]; H2_DIM];
        let std2 = (2.0 / H1_DIM as f64).sqrt();
        for row in &mut w2 {
            for cell in row {
                *cell = rng.normal(0.0, std2);
            }
        }
        let mut w3 = [[0.0; H2_DIM]; OUTPUT_DIM];
        let std3 = (2.0 / H2_DIM as f64).sqrt();
        for row in &mut w3 {
            for cell in row {
                *cell = rng.normal(0.0, std3);
            }
        }

        Self {
            w1,
            b1: [0.0; H1_DIM],
            w2,
            b2: [0.0; H2_DIM],
            w3,
            b3: [0.0; OUTPUT_DIM],
        }
    }

    fn forward(&self, x: [f64; INPUT_DIM]) -> ([f64; H1_DIM], [f64; H2_DIM], [f64; OUTPUT_DIM]) {
        let mut h1 = [0.0; H1_DIM];
        for (slot, (&bias, row)) in h1.iter_mut().zip(self.b1.iter().zip(self.w1.iter())) {
            let sum: f64 = row.iter().zip(x.iter()).map(|(&w, &xi)| w * xi).sum();
            *slot = (bias + sum).max(0.0);
        }

        let mut h2 = [0.0; H2_DIM];
        for (slot, (&bias, row)) in h2.iter_mut().zip(self.b2.iter().zip(self.w2.iter())) {
            let sum: f64 = row.iter().zip(h1.iter()).map(|(&w, &hi)| w * hi).sum();
            *slot = (bias + sum).max(0.0);
        }

        let mut logits = [0.0; OUTPUT_DIM];
        for (slot, (&bias, row)) in logits.iter_mut().zip(self.b3.iter().zip(self.w3.iter())) {
            let sum: f64 = row.iter().zip(h2.iter()).map(|(&w, &hi)| w * hi).sum();
            *slot = bias + sum;
        }
        (h1, h2, logits)
    }

    fn predict(&self, x: [f64; INPUT_DIM]) -> usize {
        let (_, _, logits) = self.forward(x);
        let mut best = 0;
        for (i, &val) in logits.iter().enumerate().skip(1) {
            if val > logits[best] {
                best = i;
            }
        }
        best
    }

    fn quantize(&self) -> QuantizedMlp {
        let q =
            |val: f64| -> i32 { (val * SCALE as f64).round().clamp(-100_000.0, 100_000.0) as i32 };

        let mut w1 = [[0; INPUT_DIM]; H1_DIM];
        let mut b1 = [0; H1_DIM];
        for ((qw_row, qb), (fw_row, &fb)) in w1
            .iter_mut()
            .zip(b1.iter_mut())
            .zip(self.w1.iter().zip(self.b1.iter()))
        {
            *qb = q(fb);
            for (dst, &src) in qw_row.iter_mut().zip(fw_row.iter()) {
                *dst = q(src);
            }
        }

        let mut w2 = [[0; H1_DIM]; H2_DIM];
        let mut b2 = [0; H2_DIM];
        for ((qw_row, qb), (fw_row, &fb)) in w2
            .iter_mut()
            .zip(b2.iter_mut())
            .zip(self.w2.iter().zip(self.b2.iter()))
        {
            *qb = q(fb);
            for (dst, &src) in qw_row.iter_mut().zip(fw_row.iter()) {
                *dst = q(src);
            }
        }

        let mut w3 = [[0; H2_DIM]; OUTPUT_DIM];
        let mut b3 = [0; OUTPUT_DIM];
        for ((qw_row, qb), (fw_row, &fb)) in w3
            .iter_mut()
            .zip(b3.iter_mut())
            .zip(self.w3.iter().zip(self.b3.iter()))
        {
            *qb = q(fb);
            for (dst, &src) in qw_row.iter_mut().zip(fw_row.iter()) {
                *dst = q(src);
            }
        }

        QuantizedMlp {
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }
}

fn clamp_fixed(x: f64) -> i64 {
    (x * SCALE as f64).round().clamp(0.0, 2048.0) as i64
}

fn generate_dataset(rng: &mut Xoshiro256StarStar) -> Vec<([i64; INPUT_DIM], Regime)> {
    let mut rows = Vec::with_capacity(12_000);
    for idx in 0..12_000 {
        let regime = match idx % 3 {
            0 => Regime::CalmRetail,
            1 => Regime::VolatileSkew,
            _ => Regime::ToxicMevBurst,
        };

        let raw = match regime {
            Regime::CalmRetail => [
                rng.uniform(0.02, 0.24) + rng.normal(0.0, 0.03),
                rng.uniform(0.00, 0.42) + rng.normal(0.0, 0.06),
                rng.uniform(0.08, 0.45) + rng.normal(0.0, 0.06),
                rng.uniform(0.04, 0.28) + rng.normal(0.0, 0.04),
                rng.uniform(0.00, 0.40) + rng.normal(0.0, 0.08),
            ],
            Regime::VolatileSkew if rng.next_f64() < 0.5 => [
                rng.uniform(0.28, 0.88) + rng.normal(0.0, 0.05),
                rng.uniform(0.18, 0.72) + rng.normal(0.0, 0.07),
                rng.uniform(0.45, 1.05) + rng.normal(0.0, 0.07),
                rng.uniform(0.32, 0.85) + rng.normal(0.0, 0.05),
                rng.uniform(0.15, 0.65) + rng.normal(0.0, 0.08),
            ],
            Regime::VolatileSkew => [
                rng.uniform(0.22, 0.65) + rng.normal(0.0, 0.05),
                rng.uniform(0.50, 1.05) + rng.normal(0.0, 0.07),
                rng.uniform(0.38, 0.90) + rng.normal(0.0, 0.07),
                rng.uniform(0.25, 0.68) + rng.normal(0.0, 0.05),
                rng.uniform(0.35, 0.85) + rng.normal(0.0, 0.08),
            ],
            Regime::ToxicMevBurst => [
                rng.uniform(0.85, 2.00) + rng.normal(0.0, 0.08),
                rng.uniform(1.05, 2.00) + rng.normal(0.0, 0.08),
                rng.uniform(0.95, 2.00) + rng.normal(0.0, 0.08),
                rng.uniform(0.75, 1.95) + rng.normal(0.0, 0.08),
                rng.uniform(0.78, 2.00) + rng.normal(0.0, 0.10),
            ],
        };

        let features = [
            clamp_fixed(raw[0]),
            clamp_fixed(raw[1]),
            clamp_fixed(raw[2]),
            clamp_fixed(raw[3]),
            clamp_fixed(raw[4]),
        ];
        rows.push((features, regime));
    }

    for i in (1..rows.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        rows.swap(i, j);
    }
    rows
}

fn sgd_batch(net: &mut FloatMlp, vel: &mut Velocity, batch: &[([i64; INPUT_DIM], Regime)]) {
    const LR: f64 = 0.05;
    const MOMENTUM: f64 = 0.85;
    const L2: f64 = 1e-4;

    let mut grads = Velocity::default();
    for &(feat, label) in batch {
        let x = feat.map(|v| v as f64 / SCALE as f64);
        let (h1, h2, logits) = net.forward(x);

        let max_l = logits[0].max(logits[1]).max(logits[2]);
        let exps = [
            (logits[0] - max_l).exp(),
            (logits[1] - max_l).exp(),
            (logits[2] - max_l).exp(),
        ];
        let sum_exp = exps[0] + exps[1] + exps[2];
        let mut d_logits = [exps[0] / sum_exp, exps[1] / sum_exp, exps[2] / sum_exp];
        d_logits[label as usize] -= 1.0;

        let mut d_h2 = [0.0; H2_DIM];
        for (i, &dl) in d_logits.iter().enumerate() {
            grads.b3[i] += dl;
            for j in 0..H2_DIM {
                grads.w3[i][j] += dl * h2[j];
                d_h2[j] += dl * net.w3[i][j];
            }
        }

        let mut d_h1 = [0.0; H1_DIM];
        for i in 0..H2_DIM {
            let grad = if h2[i] > 0.0 { d_h2[i] } else { 0.0 };
            grads.b2[i] += grad;
            for j in 0..H1_DIM {
                grads.w2[i][j] += grad * h1[j];
                d_h1[j] += grad * net.w2[i][j];
            }
        }

        for i in 0..H1_DIM {
            let grad = if h1[i] > 0.0 { d_h1[i] } else { 0.0 };
            grads.b1[i] += grad;
            for (j, &xj) in x.iter().enumerate() {
                grads.w1[i][j] += grad * xj;
            }
        }
    }

    let inv_b = 1.0 / batch.len() as f64;
    for i in 0..H1_DIM {
        vel.b1[i] = MOMENTUM * vel.b1[i] + LR * (grads.b1[i] * inv_b);
        net.b1[i] -= vel.b1[i];
        for j in 0..INPUT_DIM {
            let g = grads.w1[i][j] * inv_b + L2 * net.w1[i][j];
            vel.w1[i][j] = MOMENTUM * vel.w1[i][j] + LR * g;
            net.w1[i][j] -= vel.w1[i][j];
        }
    }
    for i in 0..H2_DIM {
        vel.b2[i] = MOMENTUM * vel.b2[i] + LR * (grads.b2[i] * inv_b);
        net.b2[i] -= vel.b2[i];
        for j in 0..H1_DIM {
            let g = grads.w2[i][j] * inv_b + L2 * net.w2[i][j];
            vel.w2[i][j] = MOMENTUM * vel.w2[i][j] + LR * g;
            net.w2[i][j] -= vel.w2[i][j];
        }
    }
    for i in 0..OUTPUT_DIM {
        vel.b3[i] = MOMENTUM * vel.b3[i] + LR * (grads.b3[i] * inv_b);
        net.b3[i] -= vel.b3[i];
        for j in 0..H2_DIM {
            let g = grads.w3[i][j] * inv_b + L2 * net.w3[i][j];
            vel.w3[i][j] = MOMENTUM * vel.w3[i][j] + LR * g;
            net.w3[i][j] -= vel.w3[i][j];
        }
    }
}

fn evaluate(
    net: &FloatMlp,
    quantized: &QuantizedMlp,
    train_samples: usize,
    test_data: &[([i64; INPUT_DIM], Regime)],
) -> TrainingMetrics {
    let mut float_correct = 0_usize;
    let mut quant_correct = 0_usize;
    let mut class_total = [0_usize; OUTPUT_DIM];
    let mut class_correct = [0_usize; OUTPUT_DIM];

    for &(feat, label) in test_data {
        let x = feat.map(|v| v as f64 / SCALE as f64);
        if net.predict(x) == label as usize {
            float_correct += 1;
        }
        let pred = quantized.infer(feat).regime;
        class_total[label as usize] += 1;
        if pred == label {
            quant_correct += 1;
            class_correct[label as usize] += 1;
        }
    }

    let test_len = test_data.len();
    TrainingMetrics {
        train_samples,
        test_samples: test_len,
        float_test_accuracy: float_correct as f64 / test_len as f64,
        quantized_test_accuracy: quant_correct as f64 / test_len as f64,
        per_class_accuracy: [
            class_correct[0] as f64 / class_total[0].max(1) as f64,
            class_correct[1] as f64 / class_total[1].max(1) as f64,
            class_correct[2] as f64 / class_total[2].max(1) as f64,
        ],
    }
}

/// Trains the neural policy deterministically and returns the quantized MLP + accuracy metrics.
///
/// # Panics
///
/// Panics if quantized held-out test accuracy falls below 95.0%.
#[must_use]
pub fn train_and_quantize() -> TrainedArtifact {
    let mut rng = Xoshiro256StarStar::from_seed(SEED);
    let dataset = generate_dataset(&mut rng);
    let train_len = 10_000;
    let train_data = &dataset[..train_len];
    let test_data = &dataset[train_len..];

    let mut net = FloatMlp::init(&mut rng);
    let mut vel = Velocity::default();

    for _epoch in 0..45 {
        for batch in train_data.chunks(64) {
            sgd_batch(&mut net, &mut vel, batch);
        }
    }

    let quantized = net.quantize();
    let metrics = evaluate(&net, &quantized, train_len, test_data);

    assert!(
        metrics.quantized_test_accuracy >= 0.95,
        "quantized accuracy {:.2}% fell below required 95.00% threshold",
        metrics.quantized_test_accuracy * 100.0
    );

    TrainedArtifact {
        model: quantized,
        metrics,
        dataset,
    }
}

#[cfg(test)]
mod tests {
    use super::train_and_quantize;

    #[test]
    fn training_is_deterministic_and_high_accuracy() {
        let a = train_and_quantize();
        let b = train_and_quantize();
        assert_eq!(a.model, b.model);
        assert_eq!(a.model.model_hash(), b.model.model_hash());
        assert!(a.metrics.quantized_test_accuracy >= 0.95);
        for acc in a.metrics.per_class_accuracy {
            assert!(acc >= 0.90, "per-class accuracy too low: {acc}");
        }
    }
}
