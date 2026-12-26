/// A rectangle of pixels that changed, or that must be drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyRect {
    /// The first column
    pub min_x: u32,
    /// The first row
    pub min_y: u32,
    /// After the last column
    pub max_x: u32,
    /// After the last row
    pub max_y: u32,
}

impl DirtyRect {
    /// A rectangle without any pixel, at the origin.
    pub const fn new_empty() -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0,
        }
    }

    /// The pixels touched by a shape of these bounds, the clip rect rounded as the rasterizers do. Negative ones
    /// saturate to 0.
    pub(crate) fn touched(min: egui::Vec2, max: egui::Vec2, clip_rect: &egui::Rect) -> Self {
        let clip_min = clip_rect.min.to_vec2() + egui::Vec2::splat(0.5);
        let clip_max = clip_rect.max.to_vec2() + egui::Vec2::splat(0.5);
        Self {
            min_x: min.x.floor().max(clip_min.x.floor()) as u32,
            min_y: min.y.floor().max(clip_min.y.floor()) as u32,
            max_x: max.x.ceil().min(clip_max.x.floor()) as u32,
            max_y: max.y.ceil().min(clip_max.y.floor()) as u32,
        }
    }

    /// The number of columns.
    #[inline]
    pub const fn width(self) -> u32 {
        self.max_x - self.min_x
    }

    /// The number of rows.
    #[inline]
    pub const fn height(self) -> u32 {
        self.max_y - self.min_y
    }

    /// The same rectangle for egui, still in pixels: divide it by `pixels_per_point` to get points.
    #[inline]
    pub const fn to_egui_rect(self) -> egui::Rect {
        egui::Rect {
            min: egui::Pos2 {
                x: self.min_x as f32,
                y: self.min_y as f32,
            },
            max: egui::Pos2 {
                x: self.max_x as f32,
                y: self.max_y as f32,
            },
        }
    }

    /// Whether it has no pixels.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.min_x == self.max_x || self.min_y == self.max_y
    }

    /// Whether both have pixels in common. Touching isn't enough.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        self.min_x < other.max_x
            && self.max_x > other.min_x
            && self.min_y < other.max_y
            && self.max_y > other.min_y
    }

    /// The pixels in both, `None` without any.
    #[inline]
    pub fn intersection(self, other: DirtyRect) -> Option<Self> {
        if self.intersects(other) {
            Some(Self {
                min_x: self.min_x.max(other.min_x),
                min_y: self.min_y.max(other.min_y),
                max_x: self.max_x.min(other.max_x),
                max_y: self.max_y.min(other.max_y),
            })
        } else {
            None
        }
    }

    /// The smallest rectangle that contains both, even when one is empty.
    #[inline]
    pub fn union(&self, other: DirtyRect) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersection_needs_both_axes() {
        let rect = |min_x, min_y, max_x, max_y| DirtyRect {
            min_x,
            min_y,
            max_x,
            max_y,
        };
        let a = rect(10, 10, 20, 20);
        assert_eq!(
            a.intersection(rect(15, 5, 30, 12)),
            Some(rect(15, 10, 20, 12))
        );
        // Beside, touching, above and below
        for other in [
            rect(30, 10, 40, 20),
            rect(20, 10, 30, 20),
            rect(10, 0, 20, 10),
            rect(10, 30, 20, 40),
        ] {
            assert_eq!(a.intersection(other), None);
            assert_eq!(other.intersection(a), None);
        }
    }
}
