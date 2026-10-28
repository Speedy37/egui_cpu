//! Paint jobs: the shapes of a frame turned into runs of items sharing a clip rect, in paint order. Shapes that are
//! rasterized natively stay shapes, the others are tessellated into meshes.

use alloc::vec::Vec;

use egui::{
    Color32, Mesh, Rect, Stroke,
    emath::{GuiRounding as _, NumExt as _, TSTransform},
    epaint::{
        ClippedShape, CornerRadiusF32, Primitive, RectShape, RoundedRect, Shape, StrokeKind,
        TessellationOptions, Tessellator,
    },
    pos2,
};

/// A rectangle filled with one color, with the anti-aliasing (or the blur) of egui's tessellation: a linear ramp
/// `feathering` wide centered on the border.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FillRect {
    pub rect: Rect,
    pub corner_radius: CornerRadiusF32,
    pub feathering: f32,
    /// Premultiplied, in the output field order once in pixels
    pub color: Color32,
}

impl FillRect {
    /// The pixels it can touch
    pub fn bounds(&self) -> Rect {
        self.rect.expand(0.5 * self.feathering)
    }

    fn scaled(mut self, pixels_per_point: f32) -> Self {
        self.rect = Rect::from_min_max(
            self.rect.min * pixels_per_point,
            self.rect.max * pixels_per_point,
        );
        self.corner_radius *= pixels_per_point;
        self.feathering *= pixels_per_point;
        self
    }
}

pub(crate) enum JobItem {
    Mesh(Mesh),
    FillRect(FillRect),
}

/// Items drawn in order with the same clip rect.
pub(crate) struct PaintJob {
    pub clip_rect: Rect,
    pub items: Vec<JobItem>,
}

impl PaintJob {
    /// The mesh to tessellate a shape with this texture into: the last item if it is a mesh of that texture.
    fn mesh(&mut self, texture_id: egui::TextureId) -> &mut Mesh {
        let reuse =
            matches!(self.items.last(), Some(JobItem::Mesh(mesh)) if mesh.texture_id == texture_id);
        if !reuse {
            self.items
                .push(JobItem::Mesh(Mesh::with_texture(texture_id)));
        }
        match self.items.last_mut() {
            Some(JobItem::Mesh(mesh)) => mesh,
            _ => unreachable!(),
        }
    }

    /// Converts the positions to pixels and the colors to `field_order`.
    pub fn scale_to_pixels(&mut self, pixels_per_point: f32, swizzle: impl Fn(Color32) -> Color32) {
        self.clip_rect = Rect::from_min_max(
            self.clip_rect.min * pixels_per_point,
            self.clip_rect.max * pixels_per_point,
        );
        for item in &mut self.items {
            match item {
                JobItem::Mesh(mesh) => {
                    for v in &mut mesh.vertices {
                        v.pos *= pixels_per_point;
                        v.color = swizzle(v.color);
                    }
                }
                JobItem::FillRect(fill) => {
                    *fill = fill.scaled(pixels_per_point);
                    fill.color = swizzle(fill.color);
                }
            }
        }
    }
}

/// Turns the shapes into paint jobs, as [`Tessellator::tessellate_shapes`] turns them into primitives.
pub(crate) fn shapes_to_jobs(
    pixels_per_point: f32,
    options: TessellationOptions,
    font_tex_size: [usize; 2],
    shapes: Vec<ClippedShape>,
) -> Vec<PaintJob> {
    // Not the font atlas' prepared discs, which egui doesn't expose: small circles are tessellated as paths
    let mut tessellator = Tessellator::new(pixels_per_point, options, font_tex_size, Vec::new());

    if options.debug_paint_clip_rects {
        // Only egui knows how to paint them
        return tessellator
            .tessellate_shapes(shapes)
            .into_iter()
            .filter_map(|prim| match prim.primitive {
                Primitive::Mesh(mesh) => Some(PaintJob {
                    clip_rect: prim.clip_rect,
                    items: alloc::vec![JobItem::Mesh(mesh)],
                }),
                Primitive::Callback(_) => None,
            })
            .collect();
    }

    let mut converter = Converter {
        tessellator,
        options,
        pixels_per_point,
        feathering: if options.feathering {
            options.feathering_size_in_pixels / pixels_per_point
        } else {
            0.0
        },
        jobs: Vec::new(),
    };
    for ClippedShape {
        clip_rect,
        shape,
        transform_after_tessellation,
    } in shapes
    {
        converter.add(clip_rect, shape, transform_after_tessellation);
    }

    let mut jobs = converter.jobs;
    for job in &mut jobs {
        job.items.retain(|item| match item {
            JobItem::Mesh(mesh) => !mesh.is_empty(),
            JobItem::FillRect(_) => true,
        });
        if options.debug_ignore_clip_rects {
            job.clip_rect = Rect::EVERYTHING;
        }
    }
    jobs.retain(|job| !job.items.is_empty());
    jobs
}

struct Converter {
    tessellator: Tessellator,
    options: TessellationOptions,
    pixels_per_point: f32,
    /// The tessellator's, in points
    feathering: f32,
    jobs: Vec<PaintJob>,
}

impl Converter {
    /// Like [`Tessellator::tessellate_clipped_shape`]
    fn add(&mut self, clip_rect: Rect, shape: Shape, transform: TSTransform) {
        if !clip_rect.is_positive() || !transform.is_valid() {
            return;
        }

        if let Shape::Vec(shapes) = shape {
            for shape in shapes {
                self.add(clip_rect, shape, transform);
            }
            return;
        }

        if let Shape::Callback(_) = shape {
            #[cfg(feature = "log")]
            log::error!("egui::epaint::Primitive::Callback(PaintCallback) not supported");
            return;
        }

        if self
            .jobs
            .last()
            .is_none_or(|job| job.clip_rect != clip_rect)
        {
            self.jobs.push(PaintJob {
                clip_rect,
                items: Vec::new(),
            });
        }
        let job = self.jobs.last_mut().expect("just pushed");

        if transform == TSTransform::IDENTITY {
            if let Shape::Rect(rect) = &shape
                && let Some(fill) =
                    fill_rect(rect, self.feathering, self.pixels_per_point, &self.options)
            {
                let culled = self.options.coarse_tessellation_culling
                    && !rect.visual_bounding_rect().intersects(clip_rect);
                if fill.color != Color32::TRANSPARENT && !culled {
                    job.items.push(JobItem::FillRect(fill));
                }
                return;
            }
            self.tessellator.set_clip_rect(clip_rect);
            let mesh = job.mesh(shape.texture_id());
            self.tessellator.tessellate_shape(shape, mesh);
        } else {
            // Tessellate in the shape's own coordinate space, then move the vertices into place, as egui does
            self.tessellator
                .set_clip_rect(transform.inverse() * clip_rect);
            let mesh = job.mesh(shape.texture_id());
            let vertex_start = mesh.vertices.len();
            self.tessellator.tessellate_shape(shape, mesh);
            for vertex in &mut mesh.vertices[vertex_start..] {
                vertex.pos = transform * vertex.pos;
            }
        }
    }
}

/// The fill of a [`RectShape`] without a stroke, with the geometry [`Tessellator::tessellate_rect`] gives it. None for
/// the rectangles to tessellate.
fn fill_rect(
    shape: &RectShape,
    feathering: f32,
    pixels_per_point: f32,
    options: &TessellationOptions,
) -> Option<FillRect> {
    let RectShape {
        mut rect,
        corner_radius,
        mut fill,
        mut stroke,
        stroke_kind,
        round_to_pixels,
        mut blur_width,
        ref brush,
        angle,
    } = *shape;
    if angle != 0.0 || brush.is_some() {
        return None;
    }

    let mut corner_radius = CornerRadiusF32::from(corner_radius);
    let round_to_pixels = round_to_pixels.unwrap_or(options.round_rects_to_pixels);

    if stroke.width == 0.0 {
        stroke.color = Color32::TRANSPARENT;
    }

    rect.min = rect.min.at_least(pos2(-1e7, -1e7));
    rect.max = rect.max.at_most(pos2(1e7, 1e7));

    if !stroke.is_empty() {
        let rect_with_stroke = match stroke_kind {
            StrokeKind::Inside => rect,
            StrokeKind::Middle => rect.expand(stroke.width * 0.5),
            StrokeKind::Outside => rect.expand(stroke.width),
        };
        if rect_with_stroke.size().min_elem() > 2.0 * stroke.width + 0.5 * feathering {
            return None;
        }
        // The stroke covers the fill, blended over it
        rect = rect_with_stroke;
        fill = stroke.color;
        stroke = Stroke::NONE;
    }

    if rect.width() <= 2.0 * feathering || rect.height() <= 2.0 * feathering {
        // egui tessellates thin rectangles as line segments: not rounded to pixels, without corners nor blur
        return Some(FillRect {
            rect,
            corner_radius: CornerRadiusF32::ZERO,
            feathering,
            color: fill,
        });
    }

    if round_to_pixels {
        rect = match stroke_kind {
            StrokeKind::Inside | StrokeKind::Outside => rect.round_to_pixels(pixels_per_point),
            // Stroke::round_rect_to_pixel
            StrokeKind::Middle => {
                let width = stroke.width;
                if width > 0.0
                    && (width <= 1.0 / pixels_per_point
                        || (pixels_per_point * width * 0.5 + 0.25).fract() > 0.5)
                {
                    rect.round_to_pixel_center(pixels_per_point)
                } else {
                    rect.round_to_pixels(pixels_per_point)
                }
            }
        };
    }

    let mut feathering = feathering;
    if feathering < blur_width {
        let eps = 0.1;
        blur_width = blur_width
            .at_most(rect.size().min_elem() - eps - 2.0 * stroke.width)
            .at_least(0.0);
        corner_radius += 0.5 * blur_width;
        feathering = feathering.max(blur_width);
    }

    // The outer border, a transparent stroke still widens it
    let original_cr = corner_radius;
    match stroke_kind {
        StrokeKind::Inside => {}
        StrokeKind::Middle => {
            rect = rect.expand(stroke.width * 0.5);
            corner_radius += stroke.width * 0.5;
        }
        StrokeKind::Outside => {
            rect = rect.expand(stroke.width);
            corner_radius += stroke.width;
        }
    }
    let min_outside_cr = stroke.width + 0.1;
    let tweak = |original: f32, cr: f32| {
        if original == 0.0 {
            0.0
        } else {
            (cr + 0.4).max(min_outside_cr)
        }
    };
    corner_radius = CornerRadiusF32 {
        nw: tweak(original_cr.nw, corner_radius.nw),
        ne: tweak(original_cr.ne, corner_radius.ne),
        sw: tweak(original_cr.sw, corner_radius.sw),
        se: tweak(original_cr.se, corner_radius.se),
    };
    let (rect, corner_radius) = RoundedRect::new(rect, corner_radius).into_parts();

    Some(FillRect {
        rect,
        corner_radius,
        feathering,
        color: fill,
    })
}
