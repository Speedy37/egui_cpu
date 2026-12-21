//! An experiment: the shapes of egui rasterized by [`vello_cpu`], a full redraw at every frame.
//!
//! Rects, circles, ellipses, paths, line segments and Bézier curves become vello paths, anti-aliased by vello
//! instead of egui's feathering. Texts, meshes and the shapes vello can't draw directly (bands, paths colored per
//! point) are tessellated by egui without feathering: each of their quads and triangles is filled with the texture
//! as an image paint, mapped by its UVs and tinted by its vertex color.
//!
//! vello renders premultiplied RGBA only: for a BGRA target, the red and blue of every color and texture are swapped,
//! which the per channel blending carries to the output.
//!
//! Kept as a reference point. Measured with vello_cpu 0.3.0, a frame of `examples/bench_render.rs` from scratch:
//!
//! | | 1920x1080 | 3840x2160 at 1.75 |
//! |---|---|---|
//! | `Direct`, one thread | 1.4 ms | 4.8 ms |
//! | vello, one thread | 12.2 ms | 35 ms |
//! | vello, 8 threads (`vello_cpu_mt`) | 6.2 ms | 10.6 ms |
//!
//! About 4000 paths per frame, mostly glyphs: encoding them takes 3.2 ms at 1080p, rasterizing them 5 ms, 13 ms
//! while the windows fade in. Against the GPU, 0.13 to 0.2% of the pixels of the demo differ at 1 px per point
//! (`compare_vello_cpu_with_gpu`): anti-aliased edges, and the edges of the shadows, a Gaussian blur in vello.

use alloc::{sync::Arc, vec::Vec};

use ahash::HashMap;
use egui::{
    Color32, Mesh, Pos2, Rect, Shape, TextureId, TextureOptions, TextureWrapMode,
    emath::{GuiRounding as _, TSTransform},
    epaint::{ClippedShape, ColorMode, PathStroke, RectShape, StrokeKind, Tessellator, TextShape},
};
use vello_cpu::{
    Image, ImageId, ImageSource, PixelMetadata, Pixmap, PixmapMut, RasterizerSettings,
    RenderContext, RenderMode, Resources, Tint, TintMode,
    kurbo::{self, Affine, BezPath, Cap, Join, Shape as _},
    peniko::{self, BlendMode, Compose, Extend, ImageQuality, ImageSampler, Mix},
};

use crate::{BufferMutRef, ColorFieldOrder};

/// The flatness of the curves, in pixels.
const TOLERANCE: f64 = 0.1;

struct Texture {
    image: ImageId,
    /// Premultiplied, in the order of the target: kept for the partial updates.
    pixels: Vec<u8>,
    size: [usize; 2],
    options: TextureOptions,
}

pub(crate) struct VelloRender {
    context: Option<RenderContext>,
    resources: Resources,
    textures: HashMap<TextureId, Texture>,
    bgra: bool,
}

impl VelloRender {
    pub fn new(order: ColorFieldOrder) -> Self {
        Self {
            context: None,
            resources: Resources::new(),
            textures: HashMap::default(),
            bgra: matches!(order, ColorFieldOrder::Bgra),
        }
    }

    /// The color in the order of the target, unpremultiplied as vello takes it.
    fn color(&self, color: Color32) -> peniko::Color {
        let [r, g, b, a] = color.to_srgba_unmultiplied();
        if self.bgra {
            peniko::Color::from_rgba8(b, g, r, a)
        } else {
            peniko::Color::from_rgba8(r, g, b, a)
        }
    }

    pub fn set_textures(&mut self, delta: &egui::TexturesDelta) {
        for (id, deltas) in &delta.set {
            for delta in deltas {
                let egui::ImageData::Color(image) = &delta.image;
                let size = image.resolution();
                let mut bytes: Vec<u8> = image.pixels().iter().flat_map(|p| p.to_array()).collect();
                if self.bgra {
                    bytes
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .for_each(|p| p.swap(0, 2));
                }
                match (delta.pos, self.textures.get_mut(id)) {
                    (Some(pos), Some(texture)) => {
                        for y in 0..size[1] {
                            let src = &bytes[y * size[0] * 4..][..size[0] * 4];
                            let start = ((pos[1] + y) * texture.size[0] + pos[0]) * 4;
                            texture.pixels[start..start + size[0] * 4].copy_from_slice(src);
                        }
                        self.resources.destroy_image(texture.image);
                        texture.image =
                            register(&mut self.resources, &texture.pixels, texture.size);
                        texture.options = delta.options;
                    }
                    _ => {
                        if let Some(old) = self.textures.remove(id) {
                            self.resources.destroy_image(old.image);
                        }
                        let image = register(&mut self.resources, &bytes, size);
                        self.textures.insert(
                            *id,
                            Texture {
                                image,
                                pixels: bytes,
                                size,
                                options: delta.options,
                            },
                        );
                    }
                }
            }
        }
    }

    pub fn free_textures<'a>(&mut self, freed: impl IntoIterator<Item = &'a TextureId>) {
        for id in freed {
            if let Some(texture) = self.textures.remove(id) {
                self.resources.destroy_image(texture.image);
            }
        }
    }

    /// Clear `buffer` and draw `shapes` in it.
    pub fn draw(
        &mut self,
        buffer: &mut BufferMutRef<'_>,
        ctx: &egui::Context,
        shapes: Vec<ClippedShape>,
        pixels_per_point: f32,
    ) {
        let (width, height) = (buffer.width as u16, buffer.height as u16);
        let mut context = match self.context.take() {
            Some(mut context) if (context.width(), context.height()) == (width, height) => {
                context.reset();
                context
            }
            _ => RenderContext::new(width, height),
        };

        let mut options = ctx.tessellation_options(|options| *options);
        // vello anti-aliases the edges of the tessellated triangles.
        options.feathering = false;
        let font_tex_size = ctx.fonts(|fonts| fonts.font_image_resolution());
        let mut frame = Frame {
            render: self,
            context: &mut context,
            tessellator: Tessellator::new(pixels_per_point, options, font_tex_size, Vec::new()),
            options,
            pixels_per_point,
            transform: Affine::IDENTITY,
            mesh: Mesh::default(),
        };
        let mut clip = None;
        for ClippedShape {
            clip_rect,
            shape,
            transform_after_tessellation,
        } in shapes
        {
            if clip != Some(clip_rect) {
                if clip.is_some() {
                    frame.context.pop_clip();
                }
                // Rounded to pixels as the scissor rects of the GPU backends.
                let min = (clip_rect.min * pixels_per_point).round();
                let max = (clip_rect.max * pixels_per_point).round();
                frame.context.reset_transform();
                frame.context.push_clip_rect(&kurbo::Rect::new(
                    f64::from(min.x),
                    f64::from(min.y),
                    f64::from(max.x),
                    f64::from(max.y),
                ));
                clip = Some(clip_rect);
            }
            frame.tessellator.set_clip_rect(clip_rect);
            frame.transform =
                Affine::scale(f64::from(pixels_per_point)) * affine(transform_after_tessellation);
            frame.shape(shape);
        }
        if clip.is_some() {
            context.pop_clip();
        }

        context.flush();
        // As wide as the stride: the columns past the width are padding.
        let stride = buffer.stride as u16;
        let bytes = buffer.data.as_flattened_mut();
        let len = usize::from(stride) * usize::from(height) * 4;
        let target = PixmapMut::new(stride, height, &mut bytes[..len])
            .expect("vello needs the padding of the last row too: stride * height pixels");
        context.render_with(
            target,
            &mut self.resources,
            RasterizerSettings {
                render_mode: RenderMode::OptimizeSpeed,
                target_init: vello_cpu::TargetInit::Clear(peniko::Color::TRANSPARENT),
                ..RasterizerSettings::default()
            },
        );
        self.context = Some(context);
    }
}

/// An image of premultiplied pixels.
fn register(resources: &mut Resources, pixels: &[u8], [width, height]: [usize; 2]) -> ImageId {
    let pixmap = Pixmap::from_parts(
        pixels.to_vec(),
        width as u16,
        height as u16,
        PixelMetadata::new(peniko::ImageAlphaType::AlphaPremultiplied, true),
    );
    resources.register_image(Arc::new(pixmap))
}

fn affine(transform: TSTransform) -> Affine {
    let scaling = f64::from(transform.scaling);
    Affine::new([
        scaling,
        0.0,
        0.0,
        scaling,
        f64::from(transform.translation.x),
        f64::from(transform.translation.y),
    ])
}

fn point(pos: Pos2) -> kurbo::Point {
    kurbo::Point::new(f64::from(pos.x), f64::from(pos.y))
}

fn rect(rect: Rect) -> kurbo::Rect {
    kurbo::Rect::new(
        f64::from(rect.min.x),
        f64::from(rect.min.y),
        f64::from(rect.max.x),
        f64::from(rect.max.y),
    )
}

fn polyline(points: &[Pos2], closed: bool) -> BezPath {
    let mut path = BezPath::new();
    let mut points = points.iter().copied().map(point);
    if let Some(first) = points.next() {
        path.move_to(first);
        points.for_each(|p| path.line_to(p));
        if closed {
            path.close_path();
        }
    }
    path
}

fn stroke_style(width: f32, join: Join, cap: Cap) -> kurbo::Stroke {
    kurbo::Stroke::new(f64::from(width))
        .with_join(join)
        .with_caps(cap)
}

/// A frame being encoded.
struct Frame<'a> {
    render: &'a mut VelloRender,
    context: &'a mut RenderContext,
    tessellator: Tessellator,
    options: egui::epaint::TessellationOptions,
    pixels_per_point: f32,
    /// From points to pixels, with the transform of the shape.
    transform: Affine,
    /// Reused for the tessellated shapes.
    mesh: Mesh,
}

impl Frame<'_> {
    /// Paint with `color`: an additive one (premultiplied, of alpha 0) is added to the target, as egui's blending
    /// does, which vello's colors of straight alpha can't say.
    fn paint(&mut self, color: Color32) {
        if color.a() == 0 {
            let [r, g, b, _] = color.to_array();
            let color = self.render.color(Color32::from_rgb(r, g, b));
            self.context.set_paint(color);
            self.context
                .set_blend_mode(BlendMode::new(Mix::Normal, Compose::Plus));
        } else {
            self.context.set_paint(self.render.color(color));
            self.context.set_blend_mode(BlendMode::default());
        }
    }

    fn fill(&mut self, color: Color32, shape: &impl kurbo::Shape) {
        if color == Color32::TRANSPARENT {
            return;
        }
        self.context.set_transform(self.transform);
        self.paint(color);
        self.context.fill_path(&shape.to_path(TOLERANCE));
    }

    fn stroke(&mut self, color: Color32, style: kurbo::Stroke, shape: &impl kurbo::Shape) {
        if color == Color32::TRANSPARENT || style.width <= 0.0 {
            return;
        }
        self.context.set_transform(self.transform);
        self.paint(color);
        self.context.set_stroke(style);
        self.context.stroke_path(&shape.to_path(TOLERANCE));
    }

    fn shape(&mut self, shape: Shape) {
        match shape {
            Shape::Noop | Shape::Callback(_) => {}
            Shape::Vec(shapes) => shapes.into_iter().for_each(|shape| self.shape(shape)),
            Shape::Rect(shape) => self.rect(&shape),
            Shape::Circle(circle) => {
                let geometry = kurbo::Circle::new(point(circle.center), f64::from(circle.radius));
                self.fill(circle.fill, &geometry);
                let stroke = stroke_style(circle.stroke.width, Join::Round, Cap::Butt);
                self.stroke(circle.stroke.color, stroke, &geometry);
            }
            Shape::Ellipse(ellipse) => {
                let geometry = kurbo::Ellipse::new(
                    point(ellipse.center),
                    (f64::from(ellipse.radius.x), f64::from(ellipse.radius.y)),
                    f64::from(ellipse.angle),
                );
                self.fill(ellipse.fill, &geometry);
                let stroke = stroke_style(ellipse.stroke.width, Join::Round, Cap::Butt);
                self.stroke(ellipse.stroke.color, stroke, &geometry);
            }
            Shape::LineSegment { mut points, stroke } => {
                if self.options.round_line_segments_to_pixels {
                    // Crisp horizontal and vertical lines, as egui snaps them.
                    let [a, b] = &mut points;
                    if a.x == b.x {
                        stroke.round_center_to_pixel(self.pixels_per_point, &mut a.x);
                        b.x = a.x;
                    }
                    if a.y == b.y {
                        stroke.round_center_to_pixel(self.pixels_per_point, &mut a.y);
                        b.y = a.y;
                    }
                }
                let geometry = kurbo::Line::new(point(points[0]), point(points[1]));
                self.stroke(
                    stroke.color,
                    stroke_style(stroke.width, Join::Miter, Cap::Butt),
                    &geometry,
                );
            }
            Shape::Path(path) if solid(&path.stroke).is_some() => {
                let geometry = polyline(&path.points, path.closed);
                if path.closed {
                    self.fill(path.fill, &geometry);
                }
                self.path_stroke(&path.stroke, &geometry);
            }
            Shape::QuadraticBezier(curve) if solid(&curve.stroke).is_some() => {
                let [a, b, c] = curve.points.map(point);
                let mut geometry = BezPath::new();
                geometry.move_to(a);
                geometry.quad_to(b, c);
                if curve.closed {
                    geometry.close_path();
                    self.fill(curve.fill, &geometry);
                }
                self.path_stroke(&curve.stroke, &geometry);
            }
            Shape::CubicBezier(curve) if solid(&curve.stroke).is_some() => {
                let [a, b, c, d] = curve.points.map(point);
                let mut geometry = BezPath::new();
                geometry.move_to(a);
                geometry.curve_to(b, c, d);
                if curve.closed {
                    geometry.close_path();
                    self.fill(curve.fill, &geometry);
                }
                self.path_stroke(&curve.stroke, &geometry);
            }
            Shape::Text(text) => self.text(&text),
            Shape::Mesh(mesh) => self.mesh(&mesh),
            // Bands, and paths colored per point.
            shape => {
                let mut mesh = core::mem::take(&mut self.mesh);
                mesh.clear();
                self.tessellator.tessellate_shape(shape, &mut mesh);
                self.mesh(&mesh);
                self.mesh = mesh;
            }
        }
    }

    fn path_stroke(&mut self, stroke: &PathStroke, geometry: &BezPath) {
        if let Some(color) = solid(stroke) {
            // `StrokeKind::Inside` and `Outside` as `Middle`.
            self.stroke(
                color,
                stroke_style(stroke.width, Join::Miter, Cap::Butt),
                geometry,
            );
        }
    }

    fn rect(&mut self, shape: &RectShape) {
        let RectShape {
            mut rect,
            corner_radius,
            fill,
            stroke,
            stroke_kind,
            round_to_pixels,
            blur_width,
            ref brush,
            angle,
        } = *shape;
        if round_to_pixels.unwrap_or(self.options.round_rects_to_pixels) {
            rect = rect.round_to_pixels(self.pixels_per_point);
        }
        let saved = self.transform;
        if angle != 0.0 {
            self.transform *= Affine::rotate_about(f64::from(angle), point(rect.center()));
        }
        let radii = |offset: f32| {
            let r = |r: u8| (f64::from(r) + f64::from(offset)).max(0.0);
            kurbo::RoundedRectRadii::new(
                r(corner_radius.nw),
                r(corner_radius.ne),
                r(corner_radius.se),
                r(corner_radius.sw),
            )
        };

        if blur_width > 0.0 {
            // A shadow: one radius, vello's Gaussian blur.
            self.context.set_transform(self.transform);
            self.paint(fill);
            self.context.fill_blurred_rounded_rect(
                &self::rect(rect),
                f32::from(corner_radius.nw),
                blur_width / 12.0_f32.sqrt(),
                false,
            );
        } else if let Some(brush) = brush
            .as_ref()
            .filter(|b| b.fill_texture_id != TextureId::default())
        {
            let geometry = kurbo::RoundedRect::from_rect(self::rect(rect), radii(0.0));
            let uv = brush.uv;
            let t0 = uv.left_top();
            let t1 = uv.right_top();
            let t2 = uv.left_bottom();
            self.image(
                brush.fill_texture_id,
                fill,
                [t0, t1, t2],
                [rect.left_top(), rect.right_top(), rect.left_bottom()],
                &geometry.to_path(TOLERANCE),
            );
        } else {
            self.fill(
                fill,
                &kurbo::RoundedRect::from_rect(self::rect(rect), radii(0.0)),
            );
        }

        if stroke.width > 0.0 {
            let offset = match stroke_kind {
                StrokeKind::Inside => -stroke.width / 2.0,
                StrokeKind::Middle => 0.0,
                StrokeKind::Outside => stroke.width / 2.0,
            };
            let geometry =
                kurbo::RoundedRect::from_rect(self::rect(rect.expand(offset)), radii(offset));
            self.stroke(
                stroke.color,
                stroke_style(stroke.width, Join::Miter, Cap::Butt),
                &geometry,
            );
        }
        self.transform = saved;
    }

    fn text(&mut self, text: &TextShape) {
        let mut mesh = core::mem::take(&mut self.mesh);
        mesh.clear();
        self.tessellator.tessellate_text(text, &mut mesh);
        self.mesh(&mesh);
        self.mesh = mesh;
    }

    /// Fill `geometry` with the texture mapped by three UVs to three positions, tinted by `color`.
    fn image(
        &mut self,
        texture: TextureId,
        color: Color32,
        uvs: [Pos2; 3],
        positions: [Pos2; 3],
        geometry: &BezPath,
    ) {
        if color.a() == 0 {
            return;
        }
        let Some((size, id, options)) = self
            .render
            .textures
            .get(&texture)
            .map(|t| (t.size, t.image, t.options))
        else {
            return;
        };
        let size = egui::vec2(size[0] as f32, size[1] as f32);
        let [t0, t1, t2] = uvs.map(|uv| uv.to_vec2() * size);
        let [p0, p1, p2] = positions;
        // The texels to positions: [dp1 dp2] = A [dt1 dt2].
        let (dt1, dt2) = (t1 - t0, t2 - t0);
        let (dp1, dp2) = (p1 - p0, p2 - p0);
        let det = dt1.x * dt2.y - dt2.x * dt1.y;
        if det.abs() < 1e-6 {
            // A single texel: its color.
            self.solid_uv(texture, color, uvs[0], geometry);
            return;
        }
        let inv = [dt2.y / det, -dt1.y / det, -dt2.x / det, dt1.x / det];
        let a = [
            dp1.x * inv[0] + dp2.x * inv[1],
            dp1.y * inv[0] + dp2.y * inv[1],
            dp1.x * inv[2] + dp2.x * inv[3],
            dp1.y * inv[2] + dp2.y * inv[3],
        ];
        let e = p0.x - (a[0] * t0.x + a[2] * t0.y);
        let f = p0.y - (a[1] * t0.x + a[3] * t0.y);
        let paint_transform = Affine::new([a[0], a[1], a[2], a[3], e, f].map(f64::from));

        // Texels landing on pixels, as egui places glyphs: nearest gives the same pixels as bilinear, faster.
        let [xx, yx, xy, yy, x, y] = (self.transform * paint_transform).as_coeffs();
        let on_pixels = (xx - 1.0).abs() < 1e-4
            && (yy - 1.0).abs() < 1e-4
            && yx.abs() < 1e-4
            && xy.abs() < 1e-4
            && (x - x.round()).abs() < 1e-3
            && (y - y.round()).abs() < 1e-3;
        let filter = match options.magnification {
            _ if on_pixels => ImageQuality::Low,
            egui::TextureFilter::Nearest => ImageQuality::Low,
            egui::TextureFilter::Linear => ImageQuality::Medium,
        };
        let extend = match options.wrap_mode {
            TextureWrapMode::ClampToEdge => Extend::Pad,
            TextureWrapMode::Repeat => Extend::Repeat,
            TextureWrapMode::MirroredRepeat => Extend::Reflect,
        };
        let image = Image {
            image: ImageSource::OpaqueId {
                id,
                may_have_transparency: true,
            },
            sampler: ImageSampler {
                x_extend: extend,
                y_extend: extend,
                quality: filter,
                alpha: 1.0,
            },
        };
        self.context.set_transform(self.transform);
        self.context.set_blend_mode(BlendMode::default());
        self.context.set_paint(image);
        self.context.set_paint_transform(paint_transform);
        if color != Color32::WHITE {
            self.context.set_tint(Some(Tint {
                color: self.render.color(color),
                mode: TintMode::Multiply,
            }));
        }
        self.context.fill_path(geometry);
        self.context.reset_tint();
        self.context.reset_paint_transform();
    }

    /// Fill with the color of a texel, tinted.
    fn solid_uv(&mut self, texture: TextureId, color: Color32, uv: Pos2, geometry: &BezPath) {
        let Some(texture) = self.render.textures.get(&texture) else {
            return;
        };
        let x = ((uv.x * texture.size[0] as f32) as usize).min(texture.size[0] - 1);
        let y = ((uv.y * texture.size[1] as f32) as usize).min(texture.size[1] - 1);
        let p = &texture.pixels[(y * texture.size[0] + x) * 4..][..4];
        // Back in RGBA, as `color` takes it.
        let texel = if self.render.bgra {
            Color32::from_rgba_premultiplied(p[2], p[1], p[0], p[3])
        } else {
            Color32::from_rgba_premultiplied(p[0], p[1], p[2], p[3])
        };
        let color = color * texel;
        if color == Color32::TRANSPARENT {
            return;
        }
        self.context.set_transform(self.transform);
        self.paint(color);
        self.context.fill_path(geometry);
    }

    /// Its quads (as egui adds rects) and triangles, each filled with the texture mapped by its UVs.
    fn mesh(&mut self, mesh: &Mesh) {
        let v = &mesh.vertices;
        let indices = &mesh.indices;
        let mut i = 0;
        while i + 3 <= indices.len() {
            let [a, b, c] = [indices[i], indices[i + 1], indices[i + 2]].map(|i| i as usize);
            let quad = indices.get(i + 3..i + 6).filter(|next| {
                // `Mesh::add_rect_with_uv`: (a, a+1, a+2), (a+2, a+1, a+3), one color.
                b == a + 1
                    && c == a + 2
                    && **next == [c as u32, b as u32, a as u32 + 3]
                    && v[a].color == v[b].color
                    && v[a].color == v[c].color
                    && v[a].color == v[a + 3].color
            });
            let (positions, color) = if quad.is_some() {
                (
                    polyline(&[v[a].pos, v[b].pos, v[a + 3].pos, v[c].pos], true),
                    v[a].color,
                )
            } else {
                // Vertex colors as their mean: no gradient in vello.
                let mean = |f: fn(Color32) -> u8| {
                    ((u16::from(f(v[a].color))
                        + u16::from(f(v[b].color))
                        + u16::from(f(v[c].color)))
                        / 3) as u8
                };
                let color = Color32::from_rgba_premultiplied(
                    mean(|c| c.r()),
                    mean(|c| c.g()),
                    mean(|c| c.b()),
                    mean(|c| c.a()),
                );
                (polyline(&[v[a].pos, v[b].pos, v[c].pos], true), color)
            };
            self.image(
                mesh.texture_id,
                color,
                [v[a].uv, v[b].uv, v[c].uv],
                [v[a].pos, v[b].pos, v[c].pos],
                &positions,
            );
            i += if quad.is_some() { 6 } else { 3 };
        }
    }
}

/// The color of a stroke of one color.
fn solid(stroke: &PathStroke) -> Option<Color32> {
    match stroke.color {
        ColorMode::Solid(color) => Some(color),
        ColorMode::UV(_) => (stroke.width <= 0.0).then_some(Color32::TRANSPARENT),
    }
}
