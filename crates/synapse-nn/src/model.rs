//! Fixed-point integer neural network matching Solidity `int256` arithmetic bit-for-bit.

use crate::keccak::keccak256;

pub const INPUT_DIM: usize = 5;
pub const H1_DIM: usize = 8;
pub const H2_DIM: usize = 4;
pub const OUTPUT_DIM: usize = 3;
pub const SCALE: i64 = 1024;

/// Discrete AMM fee regime predicted by the neural policy controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Regime {
    CalmRetail = 0,
    VolatileSkew = 1,
    ToxicMevBurst = 2,
}

impl Regime {
    #[must_use]
    pub const fn fee_bps(self) -> u16 {
        match self {
            Self::CalmRetail => 5,
            Self::VolatileSkew => 35,
            Self::ToxicMevBurst => 100,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CalmRetail => "CalmRetail",
            Self::VolatileSkew => "VolatileSkew",
            Self::ToxicMevBurst => "ToxicMevBurst",
        }
    }

    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::CalmRetail),
            1 => Some(Self::VolatileSkew),
            2 => Some(Self::ToxicMevBurst),
            _ => None,
        }
    }
}

/// Complete forward-pass result using fixed-point `SCALE = 1024` integer math.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceOutput {
    pub regime: Regime,
    pub fee_bps: u16,
    pub h1: [i64; H1_DIM],
    pub h2: [i64; H2_DIM],
    pub logits: [i64; OUTPUT_DIM],
}

/// Quantized `5 -> 8 -> 4 -> 3` multilayer perceptron with `ReLU` hidden activations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedMlp {
    pub w1: [[i32; INPUT_DIM]; H1_DIM],
    pub b1: [i32; H1_DIM],
    pub w2: [[i32; H1_DIM]; H2_DIM],
    pub b2: [i32; H2_DIM],
    pub w3: [[i32; H2_DIM]; OUTPUT_DIM],
    pub b3: [i32; OUTPUT_DIM],
}

impl QuantizedMlp {
    /// Executes exact integer-division inference matching Solidity `int256 / SCALE`.
    #[must_use]
    pub fn infer(&self, features: [i64; INPUT_DIM]) -> InferenceOutput {
        let mut h1 = [0_i64; H1_DIM];
        for (i, slot) in h1.iter_mut().enumerate() {
            let mut acc = i64::from(self.b1[i]) * SCALE;
            for (j, &x) in features.iter().enumerate() {
                acc += i64::from(self.w1[i][j]) * x;
            }
            // Signed division truncating toward zero matches Solidity `int256 / 1024`.
            *slot = (acc / SCALE).max(0);
        }

        let mut h2 = [0_i64; H2_DIM];
        for (i, slot) in h2.iter_mut().enumerate() {
            let mut acc = i64::from(self.b2[i]) * SCALE;
            for (j, &val) in h1.iter().enumerate() {
                acc += i64::from(self.w2[i][j]) * val;
            }
            *slot = (acc / SCALE).max(0);
        }

        let mut logits = [0_i64; OUTPUT_DIM];
        for (i, slot) in logits.iter_mut().enumerate() {
            let mut acc = i64::from(self.b3[i]) * SCALE;
            for (j, &val) in h2.iter().enumerate() {
                acc += i64::from(self.w3[i][j]) * val;
            }
            *slot = acc / SCALE;
        }

        let mut best_idx = 0;
        for idx in 1..OUTPUT_DIM {
            if logits[idx] > logits[best_idx] {
                best_idx = idx;
            }
        }
        let regime = Regime::from_index(best_idx).unwrap_or(Regime::CalmRetail);

        InferenceOutput {
            regime,
            fee_bps: regime.fee_bps(),
            h1,
            h2,
            logits,
        }
    }

    /// Computes the canonical `MODEL_HASH = keccak256(abi.encodePacked(int32 weights...))`.
    #[must_use]
    pub fn model_hash(&self) -> [u8; 32] {
        let mut bytes = Vec::with_capacity(99 * 4);
        for row in &self.w1 {
            for &val in row {
                bytes.extend_from_slice(&val.to_be_bytes());
            }
        }
        for &val in &self.b1 {
            bytes.extend_from_slice(&val.to_be_bytes());
        }
        for row in &self.w2 {
            for &val in row {
                bytes.extend_from_slice(&val.to_be_bytes());
            }
        }
        for &val in &self.b2 {
            bytes.extend_from_slice(&val.to_be_bytes());
        }
        for row in &self.w3 {
            for &val in row {
                bytes.extend_from_slice(&val.to_be_bytes());
            }
        }
        for &val in &self.b3 {
            bytes.extend_from_slice(&val.to_be_bytes());
        }
        keccak256(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{QuantizedMlp, Regime};

    #[test]
    fn truncation_toward_zero_matches_negative_division() {
        let mut model = QuantizedMlp {
            w1: [[0; 5]; 8],
            b1: [0; 8],
            w2: [[0; 8]; 4],
            b2: [0; 4],
            w3: [[0; 4]; 3],
            b3: [-1, 0, -2],
        };
        model.w3[0][0] = 0;
        model.b3[0] = -1;
        // Negative logit -1024 / 1024 == -1; bias 0 wins against -1 and -2.
        let out = model.infer([1024; 5]);
        assert_eq!(out.logits, [-1, 0, -2]);
        assert_eq!(out.regime, Regime::VolatileSkew);
        assert_eq!(out.fee_bps, 35);
    }
}
