//! Taking a part out of a picture (Crop image), and putting room around one for more of it to be made (Pad image).

use crate::mask::Mask;

/// The longest side of a picture these make.
pub const MOST_SIDE: usize = 16384;

/// The part of `px` (`w` pixels a row, `n` bytes each) that is `pw` x `ph` pixels from (`x`, `y`).
pub fn crop(px: &[u8], w: usize, n: usize, [x, y, pw, ph]: [usize; 4]) -> Vec<u8> {
    let rows = (y..y + ph).map(|r| &px[(r * w + x) * n..][..pw * n]);
    rows.flatten().copied().collect()
}

/// The part of a `w` x `h` picture that starts at (`x`, `y`) and is `pw` x `ph` pixels (0: all that is left), or less
/// where the picture ends. None: nothing of it is in the picture.
pub fn part_in(w: usize, h: usize, x: usize, y: usize, pw: usize, ph: usize) -> Option<[usize; 4]> {
    if x >= w || y >= h {
        return None;
    }
    let side = |left: usize, want: usize| if want == 0 { left } else { want.min(left) };
    Some([x, y, side(w - x, pw), side(h - y, ph)])
}

/// Room to put around a picture, in pixels.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub left: usize,
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
}

impl Room {
    pub fn size(&self, w: usize, h: usize) -> (usize, usize) {
        (self.left + w + self.right, self.top + h + self.bottom)
    }

    /// `px` (`w` x `h` pixels of `n` bytes) with the room around it filled with `fill`.
    pub fn around(&self, px: &[u8], w: usize, h: usize, n: usize, fill: u8) -> Vec<u8> {
        let (ow, oh) = self.size(w, h);
        let mut o = vec![fill; ow * oh * n];
        for y in 0..h {
            o[((y + self.top) * ow + self.left) * n..][..w * n].copy_from_slice(&px[y * w * n..][..w * n]);
        }
        o
    }

    /// The mask of what is to be made: 1 in the room, and in the picture the larger of `own` (a mask of its size) and
    /// how near a side with room is, falling evenly from 1 at that side to 0 `feather` pixels in.
    pub fn mask(&self, own: &Mask, feather: usize) -> Mask {
        let (w, h) = (own.w, own.h);
        let (ow, oh) = self.size(w, h);
        let mut v = vec![1.0; ow * oh];
        // (how many pixels lie between a pixel and the nearest side with room)
        let near = |at: usize, len: usize, before: usize, after: usize| {
            let a = if before > 0 { at } else { usize::MAX };
            let b = if after > 0 { len - 1 - at } else { usize::MAX };
            a.min(b)
        };
        for y in 0..h {
            let dy = near(y, h, self.top, self.bottom);
            for x in 0..w {
                let d = near(x, w, self.left, self.right).min(dy);
                let edge = if d < feather {
                    1.0 - (d + 1) as f32 / (feather + 1) as f32
                } else {
                    0.0
                };
                v[(y + self.top) * ow + self.left + x] = own.v[y * w + x].max(edge);
            }
        }
        Mask { v, w: ow, h: oh }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_ends_where_the_picture_does() {
        assert_eq!(part_in(10, 8, 2, 3, 4, 2), Some([2, 3, 4, 2]));
        assert_eq!(part_in(10, 8, 2, 3, 0, 0), Some([2, 3, 8, 5]));
        assert_eq!(part_in(10, 8, 9, 7, 100, 100), Some([9, 7, 1, 1]));
        assert_eq!(part_in(10, 8, 10, 0, 1, 1), None);
        let px: Vec<u8> = (0..24).collect(); // 4 x 3 of 2 bytes
        assert_eq!(crop(&px, 4, 2, [1, 1, 2, 2]), [10, 11, 12, 13, 18, 19, 20, 21]);
    }

    #[test]
    fn room_goes_round_the_picture_and_its_mask_blends_in() {
        let r = Room {
            left: 1,
            top: 0,
            right: 2,
            bottom: 1,
        };
        assert_eq!(
            r.around(&[1, 2, 3, 4], 2, 2, 1, 9),
            [9, 1, 2, 9, 9, 9, 3, 4, 9, 9, 9, 9, 9, 9, 9]
        );
        // no feather: only the room, and the picture's own mask
        let own = Mask {
            v: vec![0.0, 0.25, 0.0, 0.0],
            w: 2,
            h: 2,
        };
        let m = r.mask(&own, 0);
        assert_eq!((m.w, m.h), (5, 3));
        assert_eq!(
            m.v,
            [
                1.0, 0.0, 0.25, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            ]
        );
        // from the left only, falling over 3 pixels: 3/4, 2/4, 1/4, then nothing
        let r = Room {
            left: 1,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let own = Mask {
            v: vec![0.0; 5],
            w: 5,
            h: 1,
        };
        assert_eq!(r.mask(&own, 3).v, [1.0, 0.75, 0.5, 0.25, 0.0, 0.0]);
    }
}
