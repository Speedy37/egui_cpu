//! Paint jobs: the shapes of a frame turned into runs of items sharing a clip rect, in paint order. Shapes that are
//! rasterized natively stay shapes, the others are tessellated into meshes.

use alloc::{sync::Arc, vec::Vec};

use crate::{ColorFieldOrder, color::swizzle_rgba_bgra, render::egui_orient2df};
use egui::{
    Color32, Mesh, Pos2, Rect, Stroke, Vec2,
    emath::{GuiRounding as _, NumExt as _, TSTransform},
    epaint::{
        CircleShape, ClippedShape, CornerRadiusF32, Galley, Primitive, RectShape, RoundedRect,
        Shape, StrokeKind, TessellationOptions, Tessellator, TextShape,
    },
    pos2,
};

/// A rounded rectangle filled with one color and stroked inside its border with another, with the anti-aliasing (or
/// the blur) of egui's tessellation: linear ramps `feathering` wide centered on the borders. Rectangles, circles and
/// straight line segments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoxShape {
    /// The outer border
    pub rect: Rect,
    pub corner_radius: CornerRadiusF32,
    /// The number of segments egui paths each corner with, [`quadrant_segments`]: nw, ne, sw, se
    pub corner_segments: [u8; 4],
    /// The stroke is between the border and the border shrunk by its width, 0 without a stroke
    pub stroke_width: f32,
    pub feathering: f32,
    /// Premultiplied, in the output field order once in pixels
    pub fill: Color32,
    pub stroke: Color32,
    /// Where a later opaque box of the job covers it: its pixels with a center inside aren't drawn
    pub hole: Rect,
}

impl BoxShape {
    /// The pixels it can touch
    pub fn bounds(&self) -> Rect {
        self.rect.expand(0.5 * self.feathering)
    }

    fn is_visible(&self) -> bool {
        self.fill != Color32::TRANSPARENT
            || (self.stroke_width > 0.0 && self.stroke != Color32::TRANSPARENT)
    }

    fn scaled(mut self, pixels_per_point: f32) -> Self {
        self.rect = Rect::from_min_max(
            self.rect.min * pixels_per_point,
            self.rect.max * pixels_per_point,
        );
        self.corner_radius *= pixels_per_point;
        self.stroke_width *= pixels_per_point;
        self.feathering *= pixels_per_point;
        self.hole = Rect::from_min_max(
            self.hole.min * pixels_per_point,
            self.hole.max * pixels_per_point,
        );
        self
    }

    /// The rect it fully covers with an opaque color: the pixels with a center inside are overwritten
    pub fn opaque_rect(&self) -> Option<Rect> {
        let (rect, mut corner_radius) =
            if self.fill.a() == 255 && (self.stroke_width <= 0.0 || self.stroke.a() == 255) {
                (self.rect, self.corner_radius)
            } else if self.fill.a() == 255 {
                let mut corner_radius = self.corner_radius;
                corner_radius -= self.stroke_width;
                (self.rect.shrink(self.stroke_width), corner_radius)
            } else {
                return None;
            };
        corner_radius = corner_radius.at_least(0.0);
        let radius = corner_radius
            .nw
            .max(corner_radius.ne)
            .max(corner_radius.sw)
            .max(corner_radius.se);
        // Out of the corners and of the ramps
        let rect = rect.shrink(radius + 0.5 * self.feathering);
        rect.is_positive().then_some(rect)
    }
}

/// A text whose rows are only glyphs: each one a rect of pixels copied from the font atlas, tinted.
#[derive(Clone, Debug)]
pub(crate) struct TextItem {
    pub galley: Arc<Galley>,
    /// Rounded to pixels as egui does, in points
    pub pos: Pos2,
    pub override_text_color: Option<Color32>,
    pub fallback_color: Color32,
    pub opacity_factor: f32,
    /// Set when the job is scaled to pixels
    pub pixels_per_point: f32,
    pub bgra: bool,
}

impl TextItem {
    /// The color of a glyph's vertices, as [`Tessellator::tessellate_text`] resolves it, in the output order.
    #[inline]
    pub fn glyph_color(&self, color: Color32, is_color: bool) -> Color32 {
        let mut color = match self.override_text_color {
            Some(color) => color,
            None if color == Color32::PLACEHOLDER => self.fallback_color,
            None => color,
        };
        if is_color {
            // Not tinted: the glyph's own colors, with the text's alpha
            color = Color32::from_white_alpha(color.a());
        }
        if self.opacity_factor < 1.0 {
            color = color.gamma_multiply(self.opacity_factor);
        }
        if self.bgra {
            let [r, g, b, a] = swizzle_rgba_bgra(color.to_array());
            color = Color32::from_rgba_premultiplied(r, g, b, a);
        }
        color
    }

    /// The bounds of its rows, in pixels once scaled
    pub fn bounds(&self) -> Rect {
        let mut bounds = Rect::NOTHING;
        for row in &self.galley.rows {
            if !row.visuals.mesh.is_empty() {
                bounds |= row
                    .visuals
                    .mesh_bounds
                    .translate(self.pos.to_vec2() + row.pos.to_vec2());
            }
        }
        Rect::from_min_max(
            bounds.min * self.pixels_per_point,
            bounds.max * self.pixels_per_point,
        )
    }
}

pub(crate) enum JobItem {
    Mesh(Mesh),
    Box(BoxShape),
    Text(TextItem),
}

impl JobItem {
    /// For an item in pixels: its bounds, None without anything to draw. Turns the triangles of a mesh the same way,
    /// to simplify their rasterization.
    pub fn prepare(&mut self) -> Option<(Vec2, Vec2)> {
        let bounds = match self {
            Self::Mesh(mesh) => {
                if mesh.is_empty() {
                    return None;
                }
                // TODO perf: could store the area so it's not recomputed later.
                for tri in mesh.indices.as_chunks_mut::<3>().0 {
                    let [a, b, c] = tri.map(|i| mesh.vertices[i as usize].pos);
                    if egui_orient2df(&a, &b, &c) < 0.0 {
                        tri.swap(1, 2);
                    }
                }
                mesh.calc_bounds()
            }
            Self::Box(shape) => shape.bounds(),
            Self::Text(text) => text.bounds(),
        };
        Some((bounds.min.to_vec2(), bounds.max.to_vec2()))
    }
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

    /// Gives the boxes a hole where a later opaque box of the job covers them: window shadows under their window.
    fn occlude(&mut self) {
        // The largest opaque rects of the items after the current one
        let mut occluders: [Rect; 4] = [Rect::NOTHING; 4];
        for item in self.items.iter_mut().rev() {
            let JobItem::Box(shape) = item else {
                continue;
            };
            let bounds = shape.bounds();
            let area = |rect: Rect| rect.intersect(bounds).area().max(0.0);
            let best = occluders
                .iter()
                .copied()
                .filter(|rect| rect.is_positive())
                .max_by(|a, b| area(*a).total_cmp(&area(*b)));
            // Worth splitting the rows for
            if let Some(best) = best
                && area(best) >= 64.0
            {
                shape.hole = best.intersect(bounds);
            }
            if let Some(rect) = shape.opaque_rect() {
                let smallest = occluders
                    .iter_mut()
                    .min_by(|a, b| a.area().max(0.0).total_cmp(&b.area().max(0.0)))
                    .expect("not empty");
                if rect.area() > smallest.area().max(0.0) {
                    *smallest = rect;
                }
            }
        }
    }

    /// Converts the positions to pixels and the colors to `field_order`.
    pub fn scale_to_pixels(&mut self, pixels_per_point: f32, field_order: ColorFieldOrder) {
        let bgra = matches!(field_order, ColorFieldOrder::Bgra);
        let swizzle = |color: Color32| {
            if bgra {
                let [r, g, b, a] = swizzle_rgba_bgra(color.to_array());
                Color32::from_rgba_premultiplied(r, g, b, a)
            } else {
                color
            }
        };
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
                JobItem::Box(shape) => {
                    *shape = shape.scaled(pixels_per_point);
                    shape.fill = swizzle(shape.fill);
                    shape.stroke = swizzle(shape.stroke);
                }
                JobItem::Text(text) => {
                    text.pixels_per_point = pixels_per_point;
                    text.bgra = bgra;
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
                // Embedded viewports, not supported
                Primitive::Callback(_) | Primitive::Clear(_) => None,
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
            JobItem::Box(_) | JobItem::Text(_) => true,
        });
        if options.debug_ignore_clip_rects {
            job.clip_rect = Rect::EVERYTHING;
        }
    }
    jobs.retain(|job| !job.items.is_empty());
    for job in &mut jobs {
        job.occlude();
    }
    jobs
}

/// The job of this clip rect: the last one, or a new one
fn job(jobs: &mut Vec<PaintJob>, clip_rect: Rect) -> &mut PaintJob {
    if jobs.last().is_none_or(|job| job.clip_rect != clip_rect) {
        jobs.push(PaintJob {
            clip_rect,
            items: Vec::new(),
        });
    }
    jobs.last_mut().expect("just pushed")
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

        // The shapes rasterized natively: Some(None) if invisible. Transformed shapes are tessellated.
        let native = match &shape {
            _ if transform != TSTransform::IDENTITY => None,
            Shape::Rect(rect) => {
                if self.options.coarse_tessellation_culling
                    && !rect.visual_bounding_rect().intersects(clip_rect)
                {
                    Some(None)
                } else {
                    self.rect(rect)
                }
            }
            Shape::Circle(circle) => self.circle(circle, clip_rect),
            Shape::Text(text) => {
                if let Some(text) = self.text(text) {
                    // Pushed here, the job is borrowed below
                    self.push_item(clip_rect, JobItem::Text(text));
                    return;
                }
                None
            }
            Shape::LineSegment { points, stroke } => self.line_segment(*points, *stroke, clip_rect),
            _ => None,
        };
        let job = job(&mut self.jobs, clip_rect);

        if let Some(native) = native {
            if let Some(shape) = native.filter(BoxShape::is_visible) {
                job.items.push(JobItem::Box(shape));
            }
            return;
        }

        if transform == TSTransform::IDENTITY {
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

impl Converter {
    fn push_item(&mut self, clip_rect: Rect, item: JobItem) {
        job(&mut self.jobs, clip_rect).items.push(item);
    }

    /// A [`TextShape`] whose rows are only upright glyph rects: None for the texts to tessellate (rotated, italics,
    /// backgrounds, underlines and strikethroughs).
    fn text(&self, shape: &TextShape) -> Option<TextItem> {
        let TextShape {
            pos,
            ref galley,
            underline,
            override_text_color,
            fallback_color,
            opacity_factor,
            angle,
        } = *shape;
        if angle != 0.0
            || underline != Stroke::NONE
            || galley.pixels_per_point != self.pixels_per_point
        {
            return None;
        }
        for row in &galley.rows {
            let visuals = &row.visuals;
            if visuals.glyph_vertex_range != (0..visuals.mesh.vertices.len()) {
                return None;
            }
            // Italics are sheared: the left top corner isn't above the left bottom one
            if visuals
                .mesh
                .vertices
                .as_chunks::<4>()
                .0
                .iter()
                .any(|quad| quad[0].pos.x != quad[2].pos.x || quad[1].pos.x != quad[3].pos.x)
            {
                return None;
            }
        }
        Some(TextItem {
            galley: galley.clone(),
            pos: if self.options.round_text_to_pixels {
                pos.round_to_pixels(self.pixels_per_point)
            } else {
                pos
            },
            override_text_color,
            fallback_color,
            opacity_factor,
            pixels_per_point: 1.0,
            bgra: false,
        })
    }

    /// A [`RectShape`] with the geometry [`Tessellator::tessellate_rect`] gives it: Some(None) if invisible, None for
    /// the rectangles to tessellate.
    fn rect(&self, shape: &RectShape) -> Option<Option<BoxShape>> {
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
        let pixels_per_point = self.pixels_per_point;
        let feathering = self.feathering;

        let mut corner_radius = CornerRadiusF32::from(corner_radius);
        let round_to_pixels = round_to_pixels.unwrap_or(self.options.round_rects_to_pixels);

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
            if rect_with_stroke.size().min_elem() <= 2.0 * stroke.width + 0.5 * feathering {
                // The stroke covers the fill, blended over it
                rect = rect_with_stroke;
                fill = stroke.color;
                stroke = Stroke::NONE;
            }
        }

        if stroke.is_empty()
            && (rect.width() <= 2.0 * feathering || rect.height() <= 2.0 * feathering)
        {
            // egui tessellates thin rectangles as line segments: not rounded to pixels, without corners nor blur
            return Some(Some(BoxShape {
                rect,
                corner_radius: CornerRadiusF32::ZERO,
                corner_segments: [0; 4],
                stroke_width: 0.0,
                feathering,
                fill,
                stroke: Color32::TRANSPARENT,
                hole: Rect::NOTHING,
            }));
        }

        if round_to_pixels {
            rect = match stroke_kind {
                StrokeKind::Inside | StrokeKind::Outside => rect.round_to_pixels(pixels_per_point),
                StrokeKind::Middle => round_rect_to_pixel(stroke.width, pixels_per_point, rect),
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

        // The outer border, the stroke is inside it. A transparent stroke still takes its width from the fill.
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

        Some(Some(BoxShape {
            rect,
            corner_radius,
            corner_segments: [
                corner_radius.nw,
                corner_radius.ne,
                corner_radius.sw,
                corner_radius.se,
            ]
            .map(quadrant_segments),
            stroke_width: stroke.width,
            feathering,
            fill,
            stroke: stroke.color,
            hole: Rect::NOTHING,
        }))
    }

    /// A [`CircleShape`] as [`Tessellator::tessellate_circle`] paths it: the stroke outside the radius.
    fn circle(&self, shape: &CircleShape, clip_rect: Rect) -> Option<Option<BoxShape>> {
        let CircleShape {
            center,
            radius,
            fill,
            stroke,
        } = *shape;
        if radius <= 0.0
            || (self.options.coarse_tessellation_culling
                && !clip_rect.expand(radius + stroke.width).contains(center))
        {
            return Some(None);
        }
        let outer = radius + stroke.width;
        Some(Some(BoxShape {
            rect: Rect::from_center_size(center, Vec2::splat(2.0 * outer)),
            corner_radius: CornerRadiusF32::same(outer),
            // The stroke moves the vertices of the circle's path outward
            corner_segments: [quadrant_segments(radius); 4],
            stroke_width: stroke.width,
            feathering: self.feathering,
            fill,
            stroke: stroke.color,
            hole: Rect::NOTHING,
        }))
    }

    /// A horizontal or vertical line segment as [`Tessellator::tessellate_line_segment`] strokes it, None for the
    /// others.
    fn line_segment(
        &self,
        mut points: [Pos2; 2],
        stroke: Stroke,
        clip_rect: Rect,
    ) -> Option<Option<BoxShape>> {
        let [a, b] = &mut points;
        let vertical = a.x == b.x;
        if !vertical && a.y != b.y || *a == *b {
            return None;
        }
        if stroke.is_empty()
            || (self.options.coarse_tessellation_culling
                && !clip_rect.intersects(Rect::from_two_pos(*a, *b).expand(stroke.width)))
        {
            return Some(None);
        }

        let feathering = self.feathering;
        let pixels_per_point = self.pixels_per_point;
        // (along, across) the line
        let (mut along, mut across) = if vertical {
            ([a.y, b.y], a.x)
        } else {
            ([a.x, b.x], a.y)
        };
        if self.options.round_line_segments_to_pixels {
            across = round_center_to_pixel(stroke.width, pixels_per_point, across);
            // egui shrinks the line by a quarter pixel on each end before rounding them to pixel centers
            let quarter_pixel = 0.25 * feathering;
            let sign = if along[0] < along[1] { 1.0 } else { -1.0 };
            along[0] = (along[0] + sign * quarter_pixel).round_to_pixel_center(pixels_per_point);
            along[1] = (along[1] - sign * quarter_pixel).round_to_pixel_center(pixels_per_point);
        }
        // Thick lines have caps: a ramp from the ends out to a feathering past them
        let cap = if stroke.width <= 0.9 * feathering {
            0.0
        } else {
            0.5 * feathering
        };
        let (along_min, along_max) = (along[0].min(along[1]) - cap, along[0].max(along[1]) + cap);
        let (across_min, across_max) = (across - 0.5 * stroke.width, across + 0.5 * stroke.width);
        let rect = if vertical {
            Rect::from_min_max(pos2(across_min, along_min), pos2(across_max, along_max))
        } else {
            Rect::from_min_max(pos2(along_min, across_min), pos2(along_max, across_max))
        };
        Some(Some(BoxShape {
            rect,
            corner_radius: CornerRadiusF32::ZERO,
            corner_segments: [0; 4],
            stroke_width: 0.0,
            feathering,
            fill: stroke.color,
            stroke: Color32::TRANSPARENT,
            hole: Rect::NOTHING,
        }))
    }
}

/// The number of segments of a quarter circle of this radius (in points) in egui's paths, as `add_circle_quadrant`
pub(crate) fn quadrant_segments(radius: f32) -> u8 {
    match radius {
        r if r <= 0.0 => 0,
        r if r <= 2.0 => 2,
        r if r <= 5.0 => 4,
        r if r < 18.0 => 8,
        r if r < 50.0 => 16,
        _ => 32,
    }
}

/// `Stroke::round_center_to_pixel`
fn round_center_to_pixel(width: f32, pixels_per_point: f32, coord: f32) -> f32 {
    if width <= 1.0 / pixels_per_point || is_nearest_integer_odd(pixels_per_point * width) {
        coord.round_to_pixel_center(pixels_per_point)
    } else {
        coord.round_to_pixels(pixels_per_point)
    }
}

/// `Stroke::round_rect_to_pixel`
fn round_rect_to_pixel(width: f32, pixels_per_point: f32, rect: Rect) -> Rect {
    if width <= 0.0 {
        rect.round_to_pixels(pixels_per_point)
    } else if width <= 1.0 / pixels_per_point || is_nearest_integer_odd(pixels_per_point * width) {
        rect.round_to_pixel_center(pixels_per_point)
    } else {
        rect.round_to_pixels(pixels_per_point)
    }
}

/// epaint's
fn is_nearest_integer_odd(x: f32) -> bool {
    (x * 0.5 + 0.25).fract() > 0.5
}
