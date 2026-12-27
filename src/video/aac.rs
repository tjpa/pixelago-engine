//! AAC-LC sound for an MP4, by the `oxideav-aac` crate.

use oxideav_core::{AudioFrame, CodecId, CodecParameters, Frame, SampleFormat};

use super::Audio;
use crate::error::{Error, Result};

/// Samples a channel in each packet.
pub const PACKET: u32 = 1024;

/// Bits a second for one channel: where music and speech measured as good as, or better than, a common encoder's.
const BITS_A_CHANNEL: u64 = 128_000;

/// The rates AAC has a number for, up to what an MP4's sound entry can say.
const RATES: [u32; 10] = [64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000];

pub struct Coded {
    /// the packets, each `PACKET` samples a channel
    pub packets: Vec<Vec<u8>>,
    /// the decoder's configuration (AudioSpecificConfig)
    pub config: Vec<u8>,
    /// the samples a decoder gives before the sound itself, for the file to skip
    pub priming: u32,
}

pub fn encode(a: &Audio) -> Result<Coded> {
    let bad = |m: String| Error::Node(format!("Save video: the sound cannot be saved as AAC: {m}"));
    let n = a.channels.len();
    if !(1..=2).contains(&n) || a.channels.iter().any(|c| c.len() != a.channels[0].len()) {
        return Err(bad(format!("{n} channels, or channels of different lengths")));
    }
    if !RATES.contains(&a.rate) {
        return Err(bad(format!("{} samples a second", a.rate)));
    }
    let fail = |e: oxideav_core::Error| bad(e.to_string());
    let mut p = CodecParameters::audio(CodecId::new("aac"));
    p.sample_rate = Some(a.rate);
    p.channels = Some(n as u16);
    p.sample_format = Some(SampleFormat::F32P);
    p.bit_rate = Some(BITS_A_CHANNEL * n as u64);
    p.options = p.options.set("transport", "raw");
    let mut enc = oxideav_aac::codec_encoder::make_encoder(&p).map_err(fail)?;
    let config = enc.output_params().extradata.clone();
    if config.len() < 2 {
        return Err(Error::Internal("the AAC encoder gave no configuration".into()));
    }
    // (a sample past full scale, or not a number, would not be sound)
    let clean = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
    enc.send_frame(&Frame::Audio(AudioFrame {
        samples: a.channels[0].len() as u32,
        pts: None,
        data: a
            .channels
            .iter()
            .map(|c| c.iter().flat_map(|&v| clean(v).to_le_bytes()).collect())
            .collect(),
    }))
    .map_err(fail)?;
    enc.flush().map_err(fail)?;
    let mut packets = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(k) => packets.push(k.data),
            Err(oxideav_core::Error::Eof | oxideav_core::Error::NeedMore) => break,
            Err(e) => return Err(fail(e)),
        }
    }
    let need = (a.channels[0].len() as u32 + PACKET).div_ceil(PACKET);
    if (packets.len() as u32) < need {
        return Err(Error::Internal(format!(
            "the AAC encoder gave {} packets of {need}",
            packets.len()
        )));
    }
    Ok(Coded {
        packets,
        config,
        priming: PACKET,
    })
}
