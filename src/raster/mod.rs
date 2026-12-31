/// Calls `$draw!(a, b, c)` with the values of three `bool`s as literals, for it to call a function specialized for them.
macro_rules! specialize {
    ($draw:ident, $a:expr, $b:expr, $c:expr) => {
        match ($a, $b, $c) {
            (false, false, false) => $draw!(false, false, false),
            (false, false, true) => $draw!(false, false, true),
            (false, true, false) => $draw!(false, true, false),
            (false, true, true) => $draw!(false, true, true),
            (true, false, false) => $draw!(true, false, false),
            (true, false, true) => $draw!(true, false, true),
            (true, true, false) => $draw!(true, true, false),
            (true, true, true) => $draw!(true, true, true),
        }
    };
}

pub(crate) mod bary;
pub(crate) mod fan;
pub(crate) mod image;
pub(crate) mod rect;
pub(crate) mod rounded_box;
pub(crate) mod span;
pub(crate) mod text;
pub(crate) mod tri;
