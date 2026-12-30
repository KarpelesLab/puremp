//! Integer lattices. JavaScript handles own their inputs and results.
use super::matrix::{MAX_ENTRIES, index, shape};
use super::{Int, JsResult, Z, bounded};
use puremp::lattice;
use wasm_bindgen::prelude::*;

fn entry(value: Option<&Z>) -> JsResult<Int> {
    value
        .cloned()
        .map(Int)
        .ok_or_else(|| JsError::new("index out of bounds"))
}

fn check_width(width: usize, actual: usize) -> JsResult<()> {
    if width == actual {
        Ok(())
    } else {
        Err(JsError::new("target and basis dimensions differ"))
    }
}

/// A sequence of arbitrary-precision integers.
#[wasm_bindgen]
#[derive(Default)]
pub struct IntVector(pub(crate) Vec<Z>);

#[wasm_bindgen]
impl IntVector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a copy of the supplied integer.
    pub fn push(&mut self, value: &Int) {
        self.0.push(value.0.clone());
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    /// Copy an entry at a zero-based index.
    pub fn get(&self, i: f64) -> JsResult<Int> {
        entry(self.0.get(index(i)?))
    }
}

/// A rectangular integer matrix with one generator or target per row.
#[wasm_bindgen]
pub struct IntMatrix {
    cols: usize,
    rows: Vec<Vec<Z>>,
}

impl IntMatrix {
    #[cfg(feature = "lfunctions")]
    pub(crate) fn copy_matrix(a: &puremp::Matrix<Z>) -> JsResult<Self> {
        let cols = a.cols();
        shape(a.rows(), cols)?;
        let rows = (0..a.rows())
            .map(|i| a.as_slice()[i * cols..(i + 1) * cols].to_vec())
            .collect();
        Ok(Self { cols, rows })
    }

    fn basis(&self) -> JsResult<&[Vec<Z>]> {
        // Reduction can form a square Gram matrix even for very narrow inputs.
        shape(self.rows.len(), self.rows.len())?;
        Ok(&self.rows)
    }
}

#[wasm_bindgen]
impl IntMatrix {
    /// Copy the entries of a row-major integer vector.
    #[wasm_bindgen(constructor)]
    pub fn new(rows: f64, cols: f64, data: &IntVector) -> JsResult<IntMatrix> {
        let m = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let n = bounded(cols, 0, MAX_ENTRIES, "columns")? as usize;
        if shape(m, n)? != data.0.len() {
            return Err(JsError::new("matrix dimensions do not match entries"));
        }
        let rows = (0..m)
            .map(|i| data.0[i * n..(i + 1) * n].to_vec())
            .collect();
        Ok(Self { cols: n, rows })
    }

    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Copy an entry at zero-based coordinates.
    pub fn get(&self, i: f64, j: f64) -> JsResult<Int> {
        let (i, j) = (index(i)?, index(j)?);
        entry(self.rows.get(i).and_then(|row| row.get(j)))
    }

    /// Certified floating-point LLL, dropping dependent rows.
    #[wasm_bindgen(js_name=lllReduceFp)]
    pub fn lll_reduce_fp(&self) -> JsResult<IntMatrix> {
        Ok(Self {
            cols: self.cols,
            rows: lattice::lll_reduce_fp(self.basis()?),
        })
    }

    /// Run BKZ tours until convergence.
    #[wasm_bindgen(js_name=bkzReduce)]
    pub fn bkz_reduce(&self, block_size: f64) -> JsResult<IntMatrix> {
        let block = bounded(block_size, 0, u32::MAX, "block size")? as usize;
        Ok(Self {
            cols: self.cols,
            rows: lattice::bkz_reduce(self.basis()?, block),
        })
    }

    /// Return a shortest nonzero vector, or undefined for the zero lattice.
    #[wasm_bindgen(js_name=shortestVector)]
    pub fn shortest_vector(&self) -> JsResult<Option<IntVector>> {
        Ok(lattice::shortest_vector(self.basis()?).map(IntVector))
    }

    /// Find a closest vector to one target in Euclidean distance.
    #[wasm_bindgen(js_name=closestVector)]
    pub fn closest_vector(&self, target: &IntVector) -> JsResult<IntVector> {
        check_width(self.cols, target.length())?;
        Ok(IntVector(lattice::closest_vector(self.basis()?, &target.0)))
    }

    /// Find a nearby lattice point using Babai's nearest-plane approximation.
    #[wasm_bindgen(js_name=babaiNearestPlane)]
    pub fn babai_nearest_plane(&self, target: &IntVector) -> JsResult<IntVector> {
        check_width(self.cols, target.length())?;
        Ok(IntVector(lattice::babai_nearest_plane(
            self.basis()?,
            &target.0,
        )))
    }

    /// Whether target is an integer combination of the input rows.
    #[wasm_bindgen(js_name=latticeContains)]
    pub fn lattice_contains(&self, target: &IntVector) -> JsResult<bool> {
        check_width(self.cols, target.length())?;
        Ok(lattice::lattice_contains(self.basis()?, &target.0))
    }

    /// Return one coefficient per original row, or undefined for a nonmember.
    /// Dependent rows may admit multiple solutions.
    #[wasm_bindgen(js_name=latticeCoordinates)]
    pub fn lattice_coordinates(&self, target: &IntVector) -> JsResult<Option<IntVector>> {
        check_width(self.cols, target.length())?;
        Ok(lattice::lattice_coordinates(self.basis()?, &target.0).map(IntVector))
    }
}

/// A reduced integer basis for repeated closest-vector searches.
#[wasm_bindgen]
pub struct CvpPlan {
    cols: usize,
    plan: lattice::CvpPlan,
}

#[wasm_bindgen]
impl CvpPlan {
    /// Own the reduced basis independently of the input matrix.
    #[wasm_bindgen(constructor)]
    pub fn new(basis: &IntMatrix) -> JsResult<CvpPlan> {
        Ok(Self {
            cols: basis.cols,
            plan: lattice::CvpPlan::new(basis.basis()?),
        })
    }

    /// Copy the independent rows used by the plan.
    #[wasm_bindgen(js_name=reducedBasis)]
    pub fn reduced_basis(&self) -> IntMatrix {
        IntMatrix {
            cols: self.cols,
            rows: self.plan.reduced_basis().to_vec(),
        }
    }

    /// Find a nearby lattice point without enumerating alternatives.
    #[wasm_bindgen(js_name=babaiNearestPlane)]
    pub fn babai_nearest_plane(&self, target: &IntVector) -> JsResult<IntVector> {
        check_width(self.cols, target.length())?;
        Ok(IntVector(self.plan.babai_nearest_plane(&target.0)))
    }

    /// Test lattice membership exactly using the precomputed projection.
    pub fn contains(&self, target: &IntVector) -> JsResult<bool> {
        check_width(self.cols, target.length())?;
        Ok(self.plan.contains(&target.0))
    }

    /// Return coordinates in reducedBasis(), or undefined for a nonmember.
    #[wasm_bindgen(js_name=reducedCoordinates)]
    pub fn reduced_coordinates(&self, target: &IntVector) -> JsResult<Option<IntVector>> {
        check_width(self.cols, target.length())?;
        Ok(self.plan.reduced_coordinates(&target.0).map(IntVector))
    }

    /// Find a closest lattice vector to one target.
    #[wasm_bindgen(js_name=closestVector)]
    pub fn closest_vector(&self, target: &IntVector) -> JsResult<IntVector> {
        check_width(self.cols, target.length())?;
        Ok(IntVector(self.plan.closest_vector(&target.0)))
    }

    /// Return one closest lattice vector per input row, in order.
    #[wasm_bindgen(js_name=closestVectors)]
    pub fn closest_vectors(&self, targets: &IntMatrix) -> JsResult<IntMatrix> {
        check_width(self.cols, targets.cols)?;
        Ok(IntMatrix {
            cols: self.cols,
            rows: self.plan.closest_vectors(&targets.rows),
        })
    }
}
