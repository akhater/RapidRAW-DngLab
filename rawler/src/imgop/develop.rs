use std::{io, sync::Arc};

use image::{DynamicImage, ImageBuffer};

use crate::{
  RawImage,
  decoders::RawMetadata,
  formats::tiff::{DirectoryWriter, TiffWriter},
  pixarray::{Color2D, PixF32},
  rawimage::{RawImageData, RawPhotometricInterpretation},
  tags::{ExifTag, TiffCommonTag},
};

/// `samples` as three-sample pixels, without a copy when the allocation allows
/// (its capacity a multiple of three, as it is for a buffer made of pixels), by
/// a copy otherwise. A trailing partial pixel is dropped either way.
fn into_pixels3(samples: Vec<f32>) -> Vec<[f32; 3]> {
  match bytemuck::allocation::try_cast_vec::<f32, [f32; 3]>(samples) {
    Ok(pixels) => pixels,
    Err((_, samples)) => samples.chunks_exact(3).map(|x| [x[0], x[1], x[2]]).collect(),
  }
}

/// `into_pixels3` for four samples.
fn into_pixels4(samples: Vec<f32>) -> Vec<[f32; 4]> {
  match bytemuck::allocation::try_cast_vec::<f32, [f32; 4]>(samples) {
    Ok(pixels) => pixels,
    Err((_, samples)) => samples.chunks_exact(4).map(|x| [x[0], x[1], x[2], x[3]]).collect(),
  }
}

use super::{
  Dim2, Rect, convert_from_f32_scaled_u16,
  raw::{clip_at_black_balanced, clip_negative, map_3ch_to_rgb_in_place, map_4ch_to_rgb},
  sensor::bayer::{
    bilinear::Bilinear4Channel, ppg::PPGDemosaic, superpixel::{Superpixel4Channel, SuperpixelQuarterRes3Channel}, Demosaic,
  },
  sensor::xtrans::demosaic::{XTransDemosaic, XTransSuperpixelDemosaic},
  xyz::Illuminant,
};

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum ProcessingStep {
  Rescale,
  Demosaic,
  CropActiveArea,
  WhiteBalance,
  Calibrate,
  CropDefault,
  SRgb,
}

/// The demosaicing algorithm to use.
#[derive(PartialEq, Eq, Debug, Clone, Copy, Default)]
pub enum DemosaicAlgorithm {
  /// High-quality demosaicing (PPG for Bayer, Full-Res for X-Trans).
  #[default]
  Quality,
  /// High-speed demosaicing using a superpixel algorithm (e.g. for thumbnails).
  /// This reduces image dimensions by a factor of four (quarter width and height).
  Speed,
}

pub struct RawDevelopBuilder {}

#[derive(Clone)]
pub enum Intermediate {
  Monochrome(PixF32),
  ThreeColor(Color2D<f32, 3>),
  FourColor(Color2D<f32, 4>),
}

impl Intermediate {
  pub fn dim(&self) -> Dim2 {
    match self {
      Intermediate::Monochrome(pixels) => pixels.dim(),
      Intermediate::ThreeColor(pixels) => pixels.dim(),
      Intermediate::FourColor(pixels) => pixels.dim(),
    }
  }

  pub fn rect(&self) -> Rect {
    match self {
      Intermediate::Monochrome(pixels) => pixels.rect(),
      Intermediate::ThreeColor(pixels) => pixels.rect(),
      Intermediate::FourColor(pixels) => pixels.rect(),
    }
  }

  pub fn to_dynamic_image(self) -> Option<DynamicImage> {
    Some(match self {
      Intermediate::Monochrome(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.data, 0, u16::MAX);
        DynamicImage::ImageLuma16(ImageBuffer::from_raw(pixels.dim().w as u32, pixels.dim().h as u32, data)?)
      }
      Intermediate::ThreeColor(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.flatten(), 0, u16::MAX);
        DynamicImage::ImageRgb16(ImageBuffer::from_raw(pixels.dim().w as u32, pixels.dim().h as u32, data)?)
      }
      Intermediate::FourColor(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.flatten(), 0, u16::MAX);
        DynamicImage::ImageRgba16(ImageBuffer::from_raw(pixels.dim().w as u32, pixels.dim().h as u32, data)?)
      }
    })
  }
}

/// A step of the caller's own on a three-colour picture as calibration is about to
/// take it: demosaiced, its noise below black clipped, still in camera space, and
/// given the white balance calibration will apply to it. For work that has to see
/// each channel's own level, such as highlight reconstruction.
pub type BeforeWhiteBalance = Arc<dyn Fn(&mut Color2D<f32, 3>, &[f32; 4]) + Send + Sync>;

#[derive(Clone)]
pub struct RawDevelop {
  pub steps: Vec<ProcessingStep>,
  pub demosaic_algorithm: DemosaicAlgorithm,
  /// Runs before calibration's white balance on a three-colour picture; nothing
  /// runs there when it is `None`, the default.
  pub before_white_balance: Option<BeforeWhiteBalance>,
  /// A full-size Bayer picture's pixels below black keep their own colour, judged
  /// with the white balance calibration applies (`raw::clip_at_black`), instead of
  /// each channel being clipped at zero. Off by default: every develop is unchanged.
  pub keep_colour_below_black: bool,
  /// The channels the camera matrix makes negative (a colour outside sRGB) are
  /// left in, for the caller to bring into gamut, instead of each being clipped at
  /// zero. Off by default: every develop is unchanged.
  pub keep_negative_colour: bool,
}

impl Default for RawDevelop {
  fn default() -> Self {
    Self {
      steps: vec![
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::CropActiveArea,
        ProcessingStep::WhiteBalance,
        ProcessingStep::Calibrate,
        ProcessingStep::CropDefault,
        ProcessingStep::SRgb,
      ],
      demosaic_algorithm: DemosaicAlgorithm::default(),
      before_white_balance: None,
      keep_colour_below_black: false,
      keep_negative_colour: false,
    }
  }
}

impl RawDevelop {
  /// The white balance calibration applies to `rawimage`: its coefficients, or none
  /// when the develop has no white balance or calibration step, or the file has none.
  fn calibration_white_balance(&self, rawimage: &RawImage) -> [f32; 4] {
    let balances = self.steps.contains(&ProcessingStep::WhiteBalance) && self.steps.contains(&ProcessingStep::Calibrate);
    if !balances || rawimage.wb_coeffs[0].is_nan() {
      [1.0, 1.0, 1.0, 1.0]
    } else {
      rawimage.wb_coeffs
    }
  }

  /*
  pub fn linearize(rawimage: &RawImage) -> crate::Result<RgbF32> {
    todo!()
  }

  pub fn develop_monochrome_image(&self, rawimage: &RawImage) -> crate::Result<PixF32> {
    todo!()
  }

  pub fn develop_rgb_image(&self, rawimage: &RawImage) -> crate::Result<RgbF32> {
    todo!()
  }
   */

  /// Develop raw image and write result into TIFF.
  /// If demosaic is disabled or camera raw is monochrome, the TIFF
  /// has only one color channel.
  pub fn develop_intermediate(&self, rawimage: &RawImage) -> crate::Result<Intermediate> {
    self.develop_intermediate_owned(rawimage.clone())
  }

  /// `develop_intermediate`, taking the raw image by value: its samples become
  /// the intermediate's pixels without a copy, and calibration works in place,
  /// so a three-colour picture is held about twice (the samples, then the
  /// calibrated pixels) instead of four times. The result is the same, bit for bit.
  pub fn develop_intermediate_owned(&self, mut rawimage: RawImage) -> crate::Result<Intermediate> {
    if self.steps.contains(&ProcessingStep::Rescale) {
      rawimage.apply_scaling()?;
    }

    // The samples are moved out of the image, which keeps its geometry and metadata.
    let samples = std::mem::replace(&mut rawimage.data, RawImageData::Float(Vec::new())).into_f32();
    let mut intermediate = match rawimage.cpp {
      1 => Intermediate::Monochrome(PixF32::new_with(samples, rawimage.width, rawimage.height)),
      3 => Intermediate::ThreeColor(Color2D::<f32, 3>::new_with(into_pixels3(samples), rawimage.width, rawimage.height)),
      4 => Intermediate::FourColor(Color2D::<f32, 4>::new_with(into_pixels4(samples), rawimage.width, rawimage.height)),
      _ => todo!(),
    };

    let mut full_size_bayer = false;
    if self.steps.contains(&ProcessingStep::Demosaic) {
      intermediate = match &rawimage.photometric {
        RawPhotometricInterpretation::Cfa(config) => {
          log::info!(
              "Demosaicing check for '{} {}': CFA name='{}', width={}, height={}, is_rgb={}",
              rawimage.clean_make,
              rawimage.clean_model,
              config.cfa.name,
              config.cfa.width,
              config.cfa.height,
              config.cfa.is_rgb()
          );
          if let Intermediate::Monochrome(ref pixels) = intermediate {
            let roi = if self.steps.contains(&ProcessingStep::CropActiveArea) {
              rawimage.active_area.unwrap_or(pixels.rect())
            } else {
              pixels.rect()
            };
            if config.cfa.is_rgb() {
              // Check if this is an X-Trans sensor (6x6 pattern) 
              if config.cfa.is_xtrans() {
                log::info!("X-Trans pattern (6x6) detected. Applying X-Trans demosaicing ({:?}).", self.demosaic_algorithm);
                match self.demosaic_algorithm {
                  DemosaicAlgorithm::Quality => {
                    let xtrans_demosaic = XTransDemosaic::new();
                    Intermediate::ThreeColor(xtrans_demosaic.demosaic(pixels, &config.cfa, &config.colors, roi))
                  }
                  DemosaicAlgorithm::Speed => {
                    let xtrans_demosaic = XTransSuperpixelDemosaic::new();
                    Intermediate::ThreeColor(xtrans_demosaic.demosaic(pixels, &config.cfa, &config.colors, roi))
                  }
                }
              } else {
                  log::info!("RGB Bayer-like pattern detected. Applying Bayer demosaicing.");
                  match self.demosaic_algorithm {
                      DemosaicAlgorithm::Quality => {
                          full_size_bayer = true;
                          let ppg = PPGDemosaic::new();
                          Intermediate::ThreeColor(ppg.demosaic(pixels, &config.cfa, &config.colors, roi))
                      }
                      DemosaicAlgorithm::Speed => {
                          let superpixel = SuperpixelQuarterRes3Channel::new();
                          Intermediate::ThreeColor(superpixel.demosaic(pixels, &config.cfa, &config.colors, roi))
                      }
                  }
              }
            } else if config.cfa.unique_colors() == 4 {
                log::info!("4-Color pattern detected. Applying 4-channel demosaicing.");
                match self.demosaic_algorithm {
                    DemosaicAlgorithm::Quality => {
                        let linear = Bilinear4Channel::new();
                        Intermediate::FourColor(linear.demosaic(&pixels, &config.cfa, &config.colors, roi))
                    }
                    DemosaicAlgorithm::Speed => {
                        let superpixel = Superpixel4Channel::new();
                        Intermediate::FourColor(superpixel.demosaic(&pixels, &config.cfa, &config.colors, roi))
                    }
                }
            } else {
                log::warn!("Unsupported CFA pattern '{}' for demosaicing. Passing through without demosaicing.", config.cfa.name);
                Intermediate::Monochrome(pixels.clone())
            }
          } else {
            intermediate
          }
        }
        _ => intermediate,
      };
    }

    // Noise below black is clipped here, once, not sample by sample: an interpolated
    // sample averages its neighbours' noise, so a dark noisy area's mean rises less, and
    // white balance scales less of that rise into a colour cast. RAWmakase 4d3f6f8c:
    // crates/rawmakase-decode/src/demosaic.rs. X-Trans still clips each sample first.
    // With keep_colour_below_black, a full-size Bayer pixel keeps its own colour
    // (RAWmakase 23d6c1c4); the quarter-size picture keeps the clip of each channel, as
    // RAWmakase's draft does.
    match &mut intermediate {
      Intermediate::Monochrome(pixels) => pixels.for_each(|v| v.max(0.0)),
      Intermediate::ThreeColor(pixels) if self.keep_colour_below_black && full_size_bayer => {
        let wb = self.calibration_white_balance(&rawimage);
        pixels.for_each(move |p| clip_at_black_balanced(&p, &wb))
      }
      Intermediate::ThreeColor(pixels) => pixels.for_each(|p| clip_negative(&p)),
      Intermediate::FourColor(pixels) => pixels.for_each(|p| clip_negative(&p)),
    };

    if self.steps.contains(&ProcessingStep::Calibrate) {
      let found_matrix = rawimage
        .color_matrix
        .iter()
        .find(|(illuminant, _m)| **illuminant == Illuminant::D65)
        .or_else(|| rawimage.color_matrix.iter().next());

      if let Some((_illuminant, color_matrix)) = found_matrix {
        // Safety check: ensure matrix is valid length
        if color_matrix.len() % 3 == 0 {
            let mut xyz2cam: [[f32; 3]; 4] = [[0.0; 3]; 4];
            let components = color_matrix.len() / 3;
            for i in 0..components {
              for j in 0..3 {
                xyz2cam[i][j] = color_matrix[i * 3 + j];
              }
            }

            let wb = self.calibration_white_balance(&rawimage);

            log::info!("Applying calibration with wb: {:?}, xyz2cam: {:?}", wb, xyz2cam);

            if let (Some(step), Intermediate::ThreeColor(pixels)) = (&self.before_white_balance, &mut intermediate) {
              step(pixels, &wb);
            }

            intermediate = match intermediate {
              Intermediate::Monochrome(_) => intermediate,
              Intermediate::ThreeColor(mut pixels) => {
                map_3ch_to_rgb_in_place(&mut pixels, &wb, xyz2cam, self.keep_negative_colour);
                Intermediate::ThreeColor(pixels)
              }
              Intermediate::FourColor(pixels) => Intermediate::ThreeColor(map_4ch_to_rgb(&pixels, &wb, xyz2cam, self.keep_negative_colour)),
            };
        } else {
            log::warn!("Color matrix found but has invalid length. Skipping calibration.");
        }
      } else {
        log::warn!("Illuminant matrix D65 not found and no fallback available. Skipping calibration.");
      }
    }

    if self.steps.contains(&ProcessingStep::CropDefault) {
      if let Some(mut crop) = rawimage.crop_area {
        if self.steps.contains(&ProcessingStep::Demosaic) && self.steps.contains(&ProcessingStep::CropActiveArea) {
          if let Some(active_area) = rawimage.active_area {
            let intersection = crop.intersection(&active_area);
            crop = intersection.adapt(&active_area);
          }
        }
        let original_width = rawimage.active_area.map(|area| area.d.w).unwrap_or(rawimage.dim().w);
        if original_width > 0 {
            let scale_factor = intermediate.dim().w as f32 / original_width as f32;
            if (scale_factor - 1.0).abs() > 1e-6 {
                crop.scale(scale_factor);
            }
        }
        if !crop.is_empty() && crop.d != intermediate.dim() {
          log::info!("crop: {:?}, intermediate dim: {:?}, rawimage: {:?}", crop, intermediate.dim(), rawimage.dim());
          intermediate = match intermediate {
            Intermediate::Monochrome(pixels) => Intermediate::Monochrome(pixels.crop(crop)),
            Intermediate::ThreeColor(pixels) => Intermediate::ThreeColor(pixels.crop(crop)),
            Intermediate::FourColor(pixels) => Intermediate::FourColor(pixels.crop(crop)),
          };
        }
      }
    }

    if self.steps.contains(&ProcessingStep::SRgb) {
      match &mut intermediate {
        Intermediate::Monochrome(pixels) => pixels.for_each(super::srgb::srgb_apply_gamma),
        Intermediate::ThreeColor(pixels) => pixels.for_each(super::srgb::srgb_apply_gamma_n),
        Intermediate::FourColor(pixels) => pixels.for_each(super::srgb::srgb_apply_gamma_n),
      };
    }

    Ok(intermediate)
  }

  /// Develop raw image and write result into TIFF.
  /// If demosaic is disabled or camera raw is monochrome, the TIFF
  /// has only one color channel.
  pub fn develop<W>(&self, rawimage: &RawImage, md: &RawMetadata, writer: W) -> crate::Result<()>
  where
    W: io::Write + io::Seek,
  {
    let intermediate = self.develop_intermediate(rawimage)?;

    let mut tiff = TiffWriter::new(writer)?;
    let mut root_ifd = DirectoryWriter::new();
    let mut exif_ifd = DirectoryWriter::new();

    // Add EXIF version 0220
    exif_ifd.add_tag_undefined(ExifTag::ExifVersion, vec![48, 50, 50, 48]);

    md.write_exif_tags(&mut tiff, &mut root_ifd, &mut exif_ifd)?;
    root_ifd.add_tag(TiffCommonTag::Make, rawimage.clean_make.as_str());
    root_ifd.add_tag(TiffCommonTag::Model, rawimage.clean_model.as_str());

    let exif_offset = exif_ifd.build(&mut tiff)?;

    root_ifd.add_tag(TiffCommonTag::ExifIFDPointer, exif_offset);

    match intermediate {
      Intermediate::Monochrome(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.data, 0, u16::MAX);
        let (strip_rows, strips) = tiff.write_strips_lzw(&data, 1, pixels.dim(), 0)?;
        let strip_offsets: Vec<u32> = strips.iter().map(|(offset, _)| *offset).collect();
        let strip_bytes: Vec<u32> = strips.iter().map(|(_, bytes)| *bytes).collect();
        root_ifd.add_tag(TiffCommonTag::Compression, 5);
        root_ifd.add_tag(TiffCommonTag::Predictor, 1);
        root_ifd.add_tag(TiffCommonTag::StripOffsets, &strip_offsets);
        root_ifd.add_tag(TiffCommonTag::StripByteCounts, &strip_bytes);
        root_ifd.add_tag(TiffCommonTag::BitsPerSample, [16_u16]);
        root_ifd.add_tag(TiffCommonTag::SamplesPerPixel, [1_u16]);
        root_ifd.add_tag(TiffCommonTag::PhotometricInt, [1_u16]);
        root_ifd.add_tag(TiffCommonTag::RowsPerStrip, strip_rows);
        root_ifd.add_tag(TiffCommonTag::ImageWidth, pixels.width as u16);
        root_ifd.add_tag(TiffCommonTag::ImageLength, pixels.height as u16);
      }
      Intermediate::ThreeColor(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.flatten(), 0, u16::MAX);
        let (strip_rows, strips) = tiff.write_strips_lzw(&data, 3, pixels.dim(), 0)?;
        let strip_offsets: Vec<u32> = strips.iter().map(|(offset, _)| *offset).collect();
        let strip_bytes: Vec<u32> = strips.iter().map(|(_, bytes)| *bytes).collect();
        root_ifd.add_tag(TiffCommonTag::Compression, 5);
        root_ifd.add_tag(TiffCommonTag::Predictor, 1);
        root_ifd.add_tag(TiffCommonTag::StripOffsets, &strip_offsets);
        root_ifd.add_tag(TiffCommonTag::StripByteCounts, &strip_bytes);
        root_ifd.add_tag(TiffCommonTag::BitsPerSample, [16_u16, 16, 16]);
        root_ifd.add_tag(TiffCommonTag::SamplesPerPixel, [3_u16]);
        root_ifd.add_tag(TiffCommonTag::PhotometricInt, [2_u16]);
        root_ifd.add_tag(TiffCommonTag::RowsPerStrip, strip_rows);
        root_ifd.add_tag(TiffCommonTag::ImageWidth, pixels.width as u16);
        root_ifd.add_tag(TiffCommonTag::ImageLength, pixels.height as u16);
      }
      Intermediate::FourColor(pixels) => {
        let data = convert_from_f32_scaled_u16(&pixels.flatten(), 0, u16::MAX);
        let (strip_rows, strips) = tiff.write_strips_lzw(&data, 4, pixels.dim(), 0)?;
        let strip_offsets: Vec<u32> = strips.iter().map(|(offset, _)| *offset).collect();
        let strip_bytes: Vec<u32> = strips.iter().map(|(_, bytes)| *bytes).collect();
        root_ifd.add_tag(TiffCommonTag::Compression, 5);
        root_ifd.add_tag(TiffCommonTag::Predictor, 1);
        root_ifd.add_tag(TiffCommonTag::StripOffsets, &strip_offsets);
        root_ifd.add_tag(TiffCommonTag::StripByteCounts, &strip_bytes);
        root_ifd.add_tag(TiffCommonTag::BitsPerSample, [16_u16, 16, 16, 16]); // Extra-channel, even if PhotometricInt is RGB!
        root_ifd.add_tag(TiffCommonTag::SamplesPerPixel, [4_u16]);
        root_ifd.add_tag(TiffCommonTag::PhotometricInt, [2_u16]);
        root_ifd.add_tag(TiffCommonTag::RowsPerStrip, strip_rows);
        root_ifd.add_tag(TiffCommonTag::ImageWidth, pixels.width as u16);
        root_ifd.add_tag(TiffCommonTag::ImageLength, pixels.height as u16);
      }
    }

    tiff.build(root_ifd)?;

    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{
    CFA, RawImageData,
    cfa::PlaneColor,
    decoders::Camera,
    imgop::sensor::bayer::superpixel::Superpixel3Channel,
    rawimage::{BlackLevel, CFAConfig, WhiteLevel},
  };

  const BLACK: u16 = 1000;
  const WHITE: u32 = 16000;
  const X_TRANS: &str = "RBGBRGGGRGGBGGBGGRBRGRBGGGBGGRGGRGGB";

  /// `samples` as a mosaic of one sample a pixel, its levels `BLACK` and `WHITE`.
  fn mosaic(pattern: &str, planes: &str, samples: Vec<u16>, width: usize, height: usize) -> RawImage {
    let cfa = CFA::new(pattern);
    let colors = PlaneColor::new(planes);
    RawImage::new_with_data(
      Camera { cfa: cfa.clone(), plane_color: colors.clone(), ..Default::default() },
      RawImageData::Integer(samples),
      width,
      height,
      1,
      [1.0; 4],
      RawPhotometricInterpretation::Cfa(CFAConfig::new(&cfa, &colors)),
      Some(BlackLevel::new(&[BLACK], 1, 1, 1)),
      Some(WhiteLevel::new(vec![WHITE])),
      false,
    )
  }

  /// `level` counts above black, plus and minus `noise` in turn, so that each 4 x 4 block
  /// holds every colour's samples half above and half below `level`.
  fn square_noise(width: usize, height: usize, level: u16, noise: u16) -> Vec<u16> {
    (0..height)
      .flat_map(|y| (0..width).map(move |x| if (x / 2 + y / 2) % 2 == 0 { BLACK + level + noise } else { BLACK + level - noise }))
      .collect()
  }

  /// A repeatable spread of about `noise` around `level` counts above black.
  fn random_noise(width: usize, height: usize, level: u16, noise: u16) -> Vec<u16> {
    let mut state = 12345_u32;
    let mut uniform = move || {
      state = state.wrapping_mul(1664525).wrapping_add(1013904223);
      (state >> 16) as f32 / 65536.0
    };
    (0..width * height)
      .map(|_| {
        let sum: f32 = (0..12).map(|_| uniform()).sum();
        (BLACK as f32 + level as f32 + (sum - 6.0) * noise as f32) as u16
      })
      .collect()
  }

  fn three_colours(intermediate: Intermediate) -> Vec<[f32; 3]> {
    match intermediate {
      Intermediate::ThreeColor(pixels) => pixels.data,
      _ => panic!("expected three colours a pixel"),
    }
  }

  fn demosaiced(raw: &RawImage, demosaic_algorithm: DemosaicAlgorithm) -> Vec<[f32; 3]> {
    let develop = RawDevelop {
      steps: vec![ProcessingStep::Rescale, ProcessingStep::Demosaic, ProcessingStep::CropActiveArea],
      demosaic_algorithm,
      ..Default::default()
    };
    three_colours(develop.develop_intermediate(raw).unwrap())
  }

  fn scaled(raw: &RawImage) -> Vec<f32> {
    let mut raw = raw.clone();
    raw.apply_scaling().unwrap();
    raw.data.as_f32().into_owned()
  }

  #[test]
  fn scaling_keeps_a_bayer_sample_below_black_negative() {
    let raw = mosaic("RGGB", "RGB", [BLACK - 100, BLACK, BLACK + 100, BLACK].repeat(2), 4, 2);
    let span = (WHITE - BLACK as u32) as f32;
    assert_eq!(scaled(&raw)[..3], [-100.0 / span, 0.0, 100.0 / span]);
  }

  #[test]
  fn scaling_clips_an_x_trans_sample_at_black() {
    let raw = mosaic(X_TRANS, "RGB", square_noise(12, 12, 0, 100), 12, 12);
    assert!(scaled(&raw).iter().all(|v| *v >= 0.0));
  }

  #[test]
  fn scaling_clips_a_four_colour_sample_at_black() {
    let raw = mosaic("RGEB", "RGEB", square_noise(8, 8, 0, 100), 8, 8);
    assert!(scaled(&raw).iter().all(|v| *v >= 0.0));
  }

  /// Each block's samples average 10 counts above black, so that is what comes
  /// out, not the 25 they average once each is clipped at black.
  #[test]
  fn the_speed_demosaic_averages_samples_below_black_before_clipping() {
    let raw = mosaic("RGGB", "RGB", square_noise(16, 16, 10, 40), 16, 16);
    let want = 10.0 / (WHITE - BLACK as u32) as f32;
    for pixel in demosaiced(&raw, DemosaicAlgorithm::Speed) {
      for value in pixel {
        assert!((value - want).abs() < want * 1e-3, "{value} is not {want}");
      }
    }
  }

  /// An area darker than its noise comes out nearer its true level than its
  /// samples do once each is clipped at black.
  #[test]
  fn the_quality_demosaic_interpolates_samples_below_black_before_clipping() {
    let (width, height, level) = (64, 64, 20);
    let samples = random_noise(width, height, level, 60);
    let clipped_first: f32 =
      samples.iter().map(|&v| v.saturating_sub(BLACK) as f32).sum::<f32>() / samples.len() as f32 / (WHITE - BLACK as u32) as f32;
    let raw = mosaic("RGGB", "RGB", samples, width, height);
    let out = demosaiced(&raw, DemosaicAlgorithm::Quality);
    let mean: f32 = out.iter().flatten().sum::<f32>() / (out.len() * 3) as f32;
    assert!(mean < clipped_first * 0.95, "mean {mean}, clipped first {clipped_first}");
  }

  #[test]
  fn nothing_below_black_reaches_white_balance() {
    let raw = mosaic("RGGB", "RGB", random_noise(64, 64, 20, 60), 64, 64);
    for algorithm in [DemosaicAlgorithm::Quality, DemosaicAlgorithm::Speed] {
      assert!(demosaiced(&raw, algorithm).iter().flatten().all(|v| *v >= 0.0));
    }
  }

  /// Red and blue are single samples at this size and green averages two, so clipping
  /// after averaging would lower green alone and leave a dark area more magenta.
  #[test]
  fn the_half_size_superpixel_clips_each_sample_first() {
    let cfa = CFA::new("RGGB");
    let pixels = PixF32::new_with(vec![-0.25, -0.5, 0.75, 0.25], 2, 2);
    let half = Superpixel3Channel::new().demosaic(&pixels, &cfa, &PlaneColor::new("RGB"), pixels.rect());
    assert_eq!(half.data, [[0.0, 0.375, 0.25]]);
  }

  /// A picture demosaiced elsewhere, as a half-size develop's is, is clipped the same way.
  #[test]
  fn three_colours_from_elsewhere_are_clipped_before_white_balance() {
    let raw = RawImage::new_with_data(
      Camera::default(),
      RawImageData::Float(vec![-0.25, 0.5, 0.75, 0.25, -0.5, 0.0]),
      6,
      1,
      3,
      [1.0; 4],
      RawPhotometricInterpretation::LinearRaw,
      None,
      Some(WhiteLevel::new(vec![1, 1, 1])),
      false,
    );
    let develop = RawDevelop { steps: vec![ProcessingStep::WhiteBalance], ..Default::default() };
    assert_eq!(three_colours(develop.develop_intermediate(&raw).unwrap()), [[0.0, 0.5, 0.75], [0.25, 0.0, 0.0]]);
  }

  /// Three colours as a calibrated develop takes them, white balance `wb`.
  fn calibrated(values: Vec<f32>, wb: [f32; 4]) -> RawImage {
    let mut raw = RawImage::new_with_data(
      Camera::default(),
      RawImageData::Float(values),
      6,
      1,
      3,
      wb,
      RawPhotometricInterpretation::LinearRaw,
      None,
      Some(WhiteLevel::new(vec![1, 1, 1])),
      false,
    );
    raw.color_matrix.insert(Illuminant::D65, vec![0.6, -0.1, -0.05, -0.4, 1.2, 0.2, -0.1, 0.2, 0.6]);
    raw
  }

  /// The step sees the camera values with the white balance calibration is about
  /// to apply, and what it writes is what calibration takes.
  #[test]
  fn the_step_before_white_balance_sees_camera_values_and_its_result_is_calibrated() {
    let wb = [2.0, 1.0, 1.5, f32::NAN];
    let seen = Arc::new(std::sync::Mutex::new(None));
    let record = seen.clone();
    let develop = RawDevelop {
      steps: vec![ProcessingStep::WhiteBalance, ProcessingStep::Calibrate],
      before_white_balance: Some(Arc::new(move |pixels: &mut Color2D<f32, 3>, wb: &[f32; 4]| {
        *record.lock().unwrap() = Some((pixels.data.clone(), *wb));
        pixels.data[0][1] *= 2.0;
      })),
      ..Default::default()
    };
    let stepped = three_colours(develop.develop_intermediate(&calibrated(vec![0.2, 0.3, 0.4, 0.5, 0.6, 0.7], wb)).unwrap());
    let (values, given) = seen.lock().unwrap().take().unwrap();
    assert_eq!(values, [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]);
    assert_eq!(given[..3], wb[..3]);
    let plain = RawDevelop { before_white_balance: None, ..develop };
    let doubled = three_colours(plain.develop_intermediate(&calibrated(vec![0.2, 0.6, 0.4, 0.5, 0.6, 0.7], wb)).unwrap());
    assert_eq!(stepped, doubled);
  }

  /// A grey patch at 0.25% of white under noise eight times larger, as in a Nikon Z fc's
  /// shadows at ISO 204,800, white balanced with red x2 and blue x1.5, so red and blue
  /// carry more noise than green. The patch's mean colour is measured in square-root
  /// values, as colour noise reduction averages chroma. Clipping each channel at zero
  /// leaves it magenta; keeping each pixel's colour keeps it near grey.
  /// RAWmakase 23d6c1c4's `noise_clipped_at_black_keeps_its_colour`, through PPG.
  #[test]
  fn a_full_size_bayer_pixel_below_black_keeps_its_colour() {
    let (width, height) = (256, 256);
    let gain = [2.0_f32, 1.0, 1.5];
    let span = (WHITE - BLACK as u32) as f32;
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut uniform = move || {
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      ((seed >> 40) as f32 + 0.5) / (1_u64 << 24) as f32
    };
    let samples: Vec<u16> = (0..width * height)
      .map(|i| {
        let c = [[0, 1], [1, 2]][(i / width) % 2][(i % width) % 2];
        let n = (-2.0 * uniform().ln()).sqrt() * (std::f32::consts::TAU * uniform()).cos();
        (BLACK as f32 + (0.0025 / gain[c] + n * 0.02) * span).round().clamp(0.0, u16::MAX as f32) as u16
      })
      .collect();
    let mut raw = mosaic("RGGB", "RGB", samples, width, height);
    let wb = [gain[0], gain[1], gain[2], f32::NAN];
    raw.wb_coeffs = wb;
    raw.color_matrix.insert(Illuminant::D65, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let colour = |keep: bool| {
      let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
      let record = seen.clone();
      let develop = RawDevelop {
        steps: vec![ProcessingStep::Rescale, ProcessingStep::Demosaic, ProcessingStep::CropActiveArea, ProcessingStep::WhiteBalance, ProcessingStep::Calibrate],
        before_white_balance: Some(Arc::new(move |pixels: &mut Color2D<f32, 3>, _wb: &[f32; 4]| {
          *record.lock().unwrap() = pixels.data.clone();
        })),
        keep_colour_below_black: keep,
        ..Default::default()
      };
      develop.develop_intermediate(&raw).unwrap();
      let mut sum = [0_f64; 3];
      for p in seen.lock().unwrap().iter() {
        assert!(p.iter().all(|v| *v >= 0.0), "{p:?}");
        for c in 0..3 {
          sum[c] += f64::from(p[c] * wb[c]).sqrt();
        }
      }
      [sum[0], sum[2]].map(|v| (v / sum[1]).powi(2))
    };
    let [red, blue] = colour(true);
    let [red_clipped, blue_clipped] = colour(false);
    assert!(red < 1.35 && blue < 1.15, "kept: red/green {red:.3}, blue/green {blue:.3}");
    assert!(red_clipped > red && blue_clipped > blue, "clipped: red/green {red_clipped:.3}, blue/green {blue_clipped:.3}");
    eprintln!("red/green, blue/green: clipped {red_clipped:.3} {blue_clipped:.3}, kept {red:.3} {blue:.3}");
  }

  /// The quarter-size picture keeps the clip of each channel, as RAWmakase's draft does.
  #[test]
  fn the_quarter_size_picture_clips_each_channel_with_keep_colour_on() {
    let mut raw = mosaic("RGGB", "RGB", random_noise(64, 64, 20, 60), 64, 64);
    raw.wb_coeffs = [2.0, 1.0, 1.5, f32::NAN];
    let develop = |keep: bool| RawDevelop {
      steps: vec![ProcessingStep::Rescale, ProcessingStep::Demosaic, ProcessingStep::CropActiveArea],
      demosaic_algorithm: DemosaicAlgorithm::Speed,
      keep_colour_below_black: keep,
      ..Default::default()
    };
    assert_eq!(three_colours(develop(true).develop_intermediate(&raw).unwrap()), three_colours(develop(false).develop_intermediate(&raw).unwrap()));
  }

  /// The bits of every sample of an intermediate and its size.
  fn bits(intermediate: Intermediate) -> (usize, usize, Vec<u32>) {
    match intermediate {
      Intermediate::Monochrome(p) => (p.width, p.height, p.data.iter().map(|v| v.to_bits()).collect()),
      Intermediate::ThreeColor(p) => (p.width, p.height, p.data.iter().flatten().map(|v| v.to_bits()).collect()),
      Intermediate::FourColor(p) => (p.width, p.height, p.data.iter().flatten().map(|v| v.to_bits()).collect()),
    }
  }

  fn with_matrix(mut raw: RawImage) -> RawImage {
    raw.wb_coeffs = [2.0, 1.0, 1.5, f32::NAN];
    raw.color_matrix.insert(Illuminant::D65, vec![0.8309, -0.1786, -0.1095, -0.4851, 1.2736, 0.2353, -0.0956, 0.1911, 0.5534]);
    raw
  }

  /// The by-value develop gives the borrowed develop's samples, bit for bit, and
  /// leaves the borrowed image as it was.
  #[test]
  fn owned_and_borrowed_develop_give_identical_bits() {
    let steps = |extra: &[ProcessingStep]| {
      let mut steps = vec![ProcessingStep::Rescale, ProcessingStep::Demosaic, ProcessingStep::CropActiveArea, ProcessingStep::WhiteBalance, ProcessingStep::Calibrate];
      steps.extend_from_slice(extra);
      steps
    };
    let mut cases = Vec::new();
    // A Bayer mosaic, full size and quarter size, with and without the options that change calibration.
    for algorithm in [DemosaicAlgorithm::Quality, DemosaicAlgorithm::Speed] {
      for (keep_below_black, keep_negative) in [(false, false), (true, true)] {
        let develop = RawDevelop {
          steps: steps(&[ProcessingStep::CropDefault, ProcessingStep::SRgb]),
          demosaic_algorithm: algorithm,
          keep_colour_below_black: keep_below_black,
          keep_negative_colour: keep_negative,
          ..Default::default()
        };
        cases.push((develop, with_matrix(mosaic("RGGB", "RGB", random_noise(64, 48, 300, 400), 64, 48))));
      }
    }
    // Without a demosaic or a matrix, and a three-colour float picture already demosaiced.
    cases.push((RawDevelop { steps: vec![ProcessingStep::Rescale], ..Default::default() }, mosaic("RGGB", "RGB", random_noise(8, 8, 300, 100), 8, 8)));
    let mut three = with_matrix(mosaic("RGGB", "RGB", Vec::new(), 8, 8));
    three.cpp = 3;
    three.photometric = RawPhotometricInterpretation::LinearRaw;
    three.blacklevel = BlackLevel::new(&[BLACK], 1, 1, 1);
    three.data = RawImageData::Float((0..8 * 8 * 3).map(|i| BLACK as f32 + (i * 37 % 1000) as f32).collect());
    cases.push((RawDevelop { keep_negative_colour: true, ..Default::default() }, three.clone()));
    // Its allocation is longer than its length by a part of a pixel: the cast cannot apply.
    let mut odd = three.clone();
    odd.data = RawImageData::Float({
      let mut v: Vec<f32> = Vec::with_capacity(8 * 8 * 3 + 1);
      v.extend((0..8 * 8 * 3).map(|i| BLACK as f32 + (i * 37 % 1000) as f32));
      v
    });
    cases.push((RawDevelop::default(), odd));

    for (n, (develop, raw)) in cases.into_iter().enumerate() {
      let borrowed = bits(develop.develop_intermediate(&raw).unwrap());
      let owned = bits(develop.develop_intermediate_owned(raw.clone()).unwrap());
      assert_eq!(borrowed, owned, "case {n}");
    }
  }

  #[test]
  fn samples_become_pixels_in_place_when_the_allocation_allows() {
    let samples: Vec<f32> = (0..30).map(|v| v as f32).collect();
    let at = samples.as_ptr();
    let pixels = into_pixels3(samples);
    assert_eq!(pixels.as_ptr().cast::<f32>(), at, "moved, not copied");
    assert_eq!(pixels[3], [9.0, 10.0, 11.0]);
    let samples: Vec<f32> = (0..32).map(|v| v as f32).collect();
    let at = samples.as_ptr();
    let pixels = into_pixels4(samples);
    assert_eq!(pixels.as_ptr().cast::<f32>(), at, "moved, not copied");
    assert_eq!(pixels[7], [28.0, 29.0, 30.0, 31.0]);
    // A capacity that is not a whole number of pixels is copied, a partial pixel dropped.
    let mut samples: Vec<f32> = Vec::with_capacity(31);
    samples.extend((0..29).map(|v| v as f32));
    let pixels = into_pixels3(samples);
    assert_eq!(pixels.len(), 9);
    assert_eq!(pixels[8], [24.0, 25.0, 26.0]);
  }
}
