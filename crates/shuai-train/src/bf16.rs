/// A bfloat16 number: the upper half of an `f32`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[cfg(test)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
}

impl From<f32> for Bf16 {
    fn from(number: f32) -> Self {
        let bits = number.to_bits();
        // Rounds to the nearest, and to an even number in the middle.
        Self(((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16)
    }
}

impl From<Bf16> for f32 {
    fn from(number: Bf16) -> Self {
        Self::from_bits(u32::from(number.0) << 16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_round_to_the_nearest() {
        for number in [0.0, 1.0, -2.5, 1e-20] {
            let back = f32::from(Bf16::from(number));
            assert!((back - number).abs() <= number.abs() / 256.0);
        }
        assert_eq!(f32::from(Bf16::from(1.0 + 0.6 / 128.0)), 1.0 + 1.0 / 128.0);
    }
}
