//! Readings of a fitted model: its charts, atoms and shapes, and steering along them.

pub mod atlas_nerve;
pub mod atom_lens;
pub mod atom_shape_race;
pub mod steering;

#[cfg(test)]
mod tests_dose_units_2249;

#[cfg(test)]
mod tests_dose_calibration_2249;

// #2263 item 3 — requested-vs-realized chart DISPLACEMENT. The two modules
// above pin requested-vs-realized nats; realized position had no reader at all.
#[cfg(test)]
mod tests_displacement_2263;

// #2234 / #2263 item 3 — requested-vs-realized INTRINSIC (arc-length)
// displacement. The module above pins the chart-coordinate round trip in the
// chart's own parameter; this one asks whether that parameter is the intrinsic
// unit the steering surface documents.
#[cfg(test)]
mod tests_unit_speed_steering_2234;
