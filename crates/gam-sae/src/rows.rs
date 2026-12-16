//! Activation rows, from memory or from mapped `.npy` files.
//!
//! A fit reads its rows many times and in blocks, so a source only has to copy a
//! contiguous range. Row numbers are global and stable: a fit keeps each row's
//! support under its number.

use memmap2::Mmap;
use ndarray::{ArrayView2, ArrayViewMut2, s};
use std::fs::File;
use std::path::Path;

/// `len()` rows of `width()` numbers.
pub trait Rows: Sync {
    fn len(&self) -> usize;
    fn width(&self) -> usize;
    /// Copy rows `start..start + out.nrows()` into `out`.
    fn read(&self, start: usize, out: ArrayViewMut2<'_, f32>);
}

impl Rows for ArrayView2<'_, f32> {
    fn len(&self) -> usize {
        self.nrows()
    }

    fn width(&self) -> usize {
        self.ncols()
    }

    fn read(&self, start: usize, mut out: ArrayViewMut2<'_, f32>) {
        let end = start + out.nrows();
        out.assign(&self.slice(s![start..end, ..]));
    }
}

#[derive(Clone, Copy)]
enum Float {
    Half,
    Single,
}

impl Float {
    fn bytes(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Single => 4,
        }
    }
}

struct Shard {
    bytes: Mmap,
    float: Float,
    data: usize,
    rows: usize,
}

/// One activation matrix stored as one or more two-dimensional `.npy` files of
/// `<f2` or `<f4`, read in the order given.
pub struct NpyShards {
    shards: Vec<Shard>,
    /// First global row of each shard, then the total.
    starts: Vec<usize>,
    width: usize,
}

impl NpyShards {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self, String> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut starts = vec![0usize];
        let mut width = None;
        for path in paths {
            let path = path.as_ref();
            let (shard, cols) =
                open_shard(path).map_err(|error| format!("{}: {error}", path.display()))?;
            if *width.get_or_insert(cols) != cols {
                return Err(format!(
                    "{}: {cols} columns, but the first file has {}",
                    path.display(),
                    width.unwrap_or(0)
                ));
            }
            starts.push(starts[starts.len() - 1] + shard.rows);
            shards.push(shard);
        }
        let width = width.ok_or("no .npy file was given")?;
        Ok(Self {
            shards,
            starts,
            width,
        })
    }
}

fn open_shard(path: &Path) -> Result<(Shard, usize), String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    // SAFETY: the file is mapped read-only, and an activation file is not
    // rewritten while a fit reads it.
    let bytes = unsafe { Mmap::map(&file) }.map_err(|error| error.to_string())?;
    if bytes.len() < 12 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".to_string());
    }
    let (start, length) = if bytes[6] == 1 {
        (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize)
    } else {
        let length = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        (12, length as usize)
    };
    let data = start + length;
    let header = bytes
        .get(start..data)
        .and_then(|header| std::str::from_utf8(header).ok())
        .ok_or("unreadable .npy header")?;
    let float = if header.contains("<f4") {
        Float::Single
    } else if header.contains("<f2") {
        Float::Half
    } else {
        return Err(format!("the element type must be <f4 or <f2: {header}"));
    };
    if header.contains("'fortran_order': True") {
        return Err("the array must be stored by rows (C order)".to_string());
    }
    let shape: Vec<usize> = header
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(shape, _)| {
            shape
                .split(',')
                .filter_map(|n| n.trim().parse().ok())
                .collect()
        })
        .unwrap_or_default();
    let [rows, cols] = shape[..] else {
        return Err(format!("the array must have two axes: {header}"));
    };
    if bytes.len() < data + rows * cols * float.bytes() {
        return Err("the file is shorter than its header says".to_string());
    }
    let shard = Shard {
        bytes,
        float,
        data,
        rows,
    };
    Ok((shard, cols))
}

impl Rows for NpyShards {
    fn len(&self) -> usize {
        self.starts[self.shards.len()]
    }

    fn width(&self) -> usize {
        self.width
    }

    fn read(&self, start: usize, mut out: ArrayViewMut2<'_, f32>) {
        let mut index = self.starts.partition_point(|&first| first <= start) - 1;
        for (offset, mut row) in out.outer_iter_mut().enumerate() {
            while start + offset >= self.starts[index + 1] {
                index += 1;
            }
            let shard = &self.shards[index];
            let size = shard.float.bytes();
            let first = shard.data + (start + offset - self.starts[index]) * self.width * size;
            let bytes = &shard.bytes[first..first + self.width * size];
            match shard.float {
                Float::Single => {
                    for (value, raw) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                        *value = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    }
                }
                Float::Half => {
                    for (value, raw) in row.iter_mut().zip(bytes.chunks_exact(2)) {
                        *value = widen_half(u16::from_le_bytes([raw[0], raw[1]]));
                    }
                }
            }
        }
    }
}

/// IEEE half to single precision, exact.
fn widen_half(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from(half >> 10) & 0x1f;
    let mantissa = u32::from(half) & 0x3ff;
    let magnitude = match exponent {
        0 => (mantissa as f32 * 2.0f32.powi(-24)).to_bits(),
        0x1f => 0x7f80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use std::io::Write;

    fn write_npy(path: &Path, kind: &str, rows: usize, cols: usize, data: &[u8]) {
        let mut header =
            format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut file = File::create(path).unwrap();
        file.write_all(b"\x93NUMPY\x01\x00").unwrap();
        file.write_all(&(header.len() as u16).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(data).unwrap();
    }

    #[test]
    fn half_precision_widens_exactly() {
        assert_eq!(widen_half(0x3c00), 1.0);
        assert_eq!(widen_half(0xc000), -2.0);
        assert_eq!(widen_half(0x0001), 2.0f32.powi(-24));
        assert_eq!(widen_half(0x0200), 2.0f32.powi(-15));
        assert_eq!(widen_half(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(widen_half(0x7c00), f32::INFINITY);
        assert!(widen_half(0x7e00).is_nan());
    }

    #[test]
    fn a_read_crosses_shards_of_either_precision() {
        let folder = std::env::temp_dir().join(format!("gam-sae-rows-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (first, second) = (folder.join("a.npy"), folder.join("b.npy"));
        let singles: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let halves: Vec<u8> = [0x3c00u16, 0xc000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_npy(&first, "<f4", 2, 2, &singles);
        write_npy(&second, "<f2", 1, 2, &halves);
        let rows = NpyShards::open(&[&first, &second]).unwrap();
        assert_eq!((rows.len(), rows.width()), (3, 2));
        let mut out = Array2::zeros((2, 2));
        rows.read(1, out.view_mut());
        assert_eq!(out, ndarray::array![[3.0, 4.0], [1.0, -2.0]]);
        // A network file system keeps the name of a mapped file in the folder.
        drop(rows);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
