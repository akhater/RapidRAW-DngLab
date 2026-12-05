use std::io::Read;

use libflate::zlib::Decoder;

use crate::{
  bits::{Binary16, Binary24, Binary32, Endian, FloatingPointParameters, extend_binary_floating_point},
  decompressors::{Decompressor, LineIteratorMut, packed::PackedDecompressor},
};

// Follows dnglab e8f03dbac ("Complete Deflate support for floating point DNG
// data"): predictor 1 (none) is read like uncompressed data, and an
// unsupported predictor or bit depth, or a broken zlib stream, is an error
// instead of a panic. Drop this when the fork moves past that commit.

#[derive(Debug)]
pub struct DeflateDecompressor {
  /// Horizontal delta stride in bytes for the floating point predictor:
  /// `cpp × bytes_per_component`, or `None` if no predictor is used.
  pred_factor: Option<usize>,
  /// Bits per sample (16, 24, or 32).
  bps: u32,
  /// Byte order of the samples if no predictor is used
  endian: Endian,
}

impl DeflateDecompressor {
  /// `predictor` is the TIFF `Predictor` tag: 1 (none), 3, 34894 or 34895.
  /// Any other predictor, or a bit depth other than 16, 24 or 32, is an error.
  pub fn new(cpp: usize, predictor: u16, bps: u32, endian: Endian) -> std::result::Result<Self, String> {
    let pred_factor = match predictor {
      1 => None,
      3 => Some(cpp),
      34894 => Some(2 * cpp),
      34895 => Some(4 * cpp),
      _ => return Err(format!("DeflateDecompressor: unsupported predictor {predictor}")),
    };
    if ![16, 24, 32].contains(&bps) {
      return Err(format!("DeflateDecompressor: unsupported bit depth: {bps} bps"));
    }
    Ok(Self { pred_factor, bps, endian })
  }
}

fn decode_delta_bytes(src: &mut [u8], factor: usize) {
  for col in factor..src.len() {
    src[col] = src[col].wrapping_add(src[col - factor]);
  }
}

fn decode_fp_delta_row<NARROW: FloatingPointParameters>(line: &mut [f32], row: &[u8], line_width: usize) {
  for (col, pix) in line.iter_mut().enumerate() {
    let mut tmp = [0; 4];
    assert!(NARROW::STORAGE_BYTES <= tmp.len());

    for c in 0..NARROW::STORAGE_BYTES {
      tmp[c] = row[col + c * line_width];
    }
    let value = u32::from_be_bytes(tmp) >> (u32::BITS as usize - NARROW::STORAGE_WIDTH);
    // 32-bit values are already f32, extending would fail for subnormal values
    *pix = if NARROW::STORAGE_WIDTH == Binary32::STORAGE_WIDTH {
      f32::from_bits(value)
    } else {
      f32::from_bits(extend_binary_floating_point::<NARROW, Binary32>(value))
    };
  }
}

impl<'a> Decompressor<'a, f32> for DeflateDecompressor {
  fn decompress(&self, src: &[u8], skip_rows: usize, lines: impl LineIteratorMut<'a, f32>, line_width: usize) -> std::result::Result<(), String> {
    let mut decoder = Decoder::new(src).map_err(|err| err.to_string())?;
    let mut decoded_data = Vec::new();
    decoder.read_to_end(&mut decoded_data).map_err(|err| err.to_string())?;

    let row_bytes = self.bps as usize / 8 * line_width;
    if decoded_data.len() != row_bytes * (skip_rows + lines.len()) {
      return Err("DeflateDecompressor: buffer length mismatch".to_string());
    }

    let Some(pred_factor) = self.pred_factor else {
      // No predictor, samples are stored like uncompressed data
      return PackedDecompressor::new(self.bps, self.endian).decompress(&decoded_data, skip_rows, lines, line_width);
    };

    for (line, row) in lines.zip(decoded_data.chunks_exact_mut(row_bytes).skip(skip_rows)) {
      debug_assert_eq!(line.len(), line_width);
      decode_delta_bytes(row, pred_factor);

      match self.bps {
        16 => decode_fp_delta_row::<Binary16>(line, row, line_width),
        24 => decode_fp_delta_row::<Binary24>(line, row, line_width),
        _ => decode_fp_delta_row::<Binary32>(line, row, line_width),
      }
    }

    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use std::io::Write;

  use libflate::zlib::Encoder;

  use super::*;

  // Tests from dnglab e8f03dbac: rawler/src/decompressors/deflate.rs

  fn zlib(data: &[u8]) -> Vec<u8> {
    let mut encoder = Encoder::new(Vec::new()).unwrap();
    encoder.write_all(data).unwrap();
    encoder.finish().into_result().unwrap()
  }

  fn decode_float(src: &[u8], cpp: usize, predictor: u16, bps: u32, endian: Endian, width: usize, height: usize) -> std::result::Result<Vec<f32>, String> {
    let mut out = vec![0.0_f32; width * height];
    DeflateDecompressor::new(cpp, predictor, bps, endian)?.decompress(src, 0, out.chunks_exact_mut(width), width)?;
    Ok(out)
  }

  /// Apply the floating point predictor (byte-plane shuffle and byte delta) to f32 rows
  fn encode_fp_predictor(samples: &[f32], width: usize, pred_factor: usize) -> Vec<u8> {
    let mut data = Vec::new();
    for row in samples.chunks_exact(width) {
      let mut bytes = vec![0_u8; width * 4];
      for (col, v) in row.iter().enumerate() {
        for (b, byte) in v.to_be_bytes().into_iter().enumerate() {
          bytes[b * width + col] = byte;
        }
      }
      for i in (pred_factor..bytes.len()).rev() {
        bytes[i] = bytes[i].wrapping_sub(bytes[i - pred_factor]);
      }
      data.extend_from_slice(&bytes);
    }
    zlib(&data)
  }

  #[test]
  fn deflate_float_no_predictor() -> std::result::Result<(), String> {
    let samples = [0.0_f32, 0.25, 1.0, 1234.5, -2.0, 0.001];
    let le: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let be: Vec<u8> = samples.iter().flat_map(|v| v.to_be_bytes()).collect();
    assert_eq!(decode_float(&zlib(&le), 1, 1, 32, Endian::Little, 3, 2)?, samples);
    assert_eq!(decode_float(&zlib(&be), 1, 1, 32, Endian::Big, 3, 2)?, samples);

    // Half float: 0.0, 0.5, 1.0, 2.0
    let half: Vec<u8> = [0x0000_u16, 0x3800, 0x3C00, 0x4000].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(decode_float(&zlib(&half), 1, 1, 16, Endian::Little, 2, 2)?, [0.0, 0.5, 1.0, 2.0]);
    Ok(())
  }

  #[test]
  fn deflate_float_fp_predictor() -> std::result::Result<(), String> {
    let width = 8;
    let mut samples: Vec<f32> = (0..width * 3).map(|i| i as f32 * 0.37 - 2.0).collect();
    samples[5] = f32::from_bits(1); // Subnormal value
    // Predictor 3/34894/34895 compares bytes 1/2/4 samples to the left
    for (cpp, predictor, mult) in [(1, 3, 1), (2, 3, 1), (1, 34894, 2), (2, 34894, 2), (1, 34895, 4)] {
      let src = encode_fp_predictor(&samples, width, cpp * mult);
      assert_eq!(
        decode_float(&src, cpp, predictor, 32, Endian::Little, width, 3)?,
        samples,
        "cpp {cpp}, predictor {predictor}"
      );
    }
    Ok(())
  }

  #[test]
  fn deflate_float_rejects_invalid_parameters() {
    assert!(DeflateDecompressor::new(1, 2, 32, Endian::Little).is_err());
    assert!(DeflateDecompressor::new(1, 7, 32, Endian::Little).is_err());
    assert!(DeflateDecompressor::new(1, 3, 8, Endian::Little).is_err());
  }

  /// A broken zlib stream is an error, not a panic.
  #[test]
  fn deflate_float_reports_a_broken_stream() {
    assert!(decode_float(&[0x78, 0x9c, 0xff, 0xff], 1, 3, 32, Endian::Little, 2, 1).is_err());
  }
}
