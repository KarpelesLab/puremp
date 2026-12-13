//! Exact linear programming with rational coefficients and nonnegative
//! variables. [`simplex`] solves `maximize c·x` subject to `Ax ≤ b` and
//! `x ≥ 0`. [`LinearProgram`] also handles minimization, equalities and
//! lower bounds. To model a free variable, use the difference of two
//! nonnegative variables.
//!
//! The solver uses a dense two-phase primal simplex tableau and Bland's
//! pivot rule. Arithmetic and all comparisons are exact. The tableau can be
//! large and simplex can require exponentially many pivots in the worst case.
//!
//! ```
//! use puremp::{LinearProgram, LpResult, Rational, Relation};
//! let r = |n: i64| Rational::from(n);
//! let mut lp = LinearProgram::new(vec![r(1), r(1)]);
//! lp.add_constraint(vec![r(2), r(1)], Relation::Le, r(4));
//! lp.add_constraint(vec![r(1), r(2)], Relation::Le, r(4));
//! let LpResult::Optimal { solution, value } = lp.maximize() else { panic!() };
//! assert_eq!(value.to_string(), "8/3");
//! assert_eq!(solution[0].to_string(), "4/3");
//! ```

use alloc::{vec, vec::Vec};

use crate::{Matrix, Rational};

/// The comparison in a linear constraint `a·x (relation) b`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    /// Less than or equal to.
    Le,
    /// Equal to.
    Eq,
    /// Greater than or equal to.
    Ge,
}

impl Relation {
    fn reversed(self) -> Self {
        match self {
            Self::Le => Self::Ge,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
        }
    }
}

/// Outcome of solving a linear program. Coordinates refer to the original
/// variables in objective order, excluding any slack and artificial variables.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LpResult {
    /// A finite optimum.
    Optimal {
        /// A feasible assignment attaining the optimum.
        solution: Vec<Rational>,
        /// Objective evaluated at `solution`.
        value: Rational,
    },
    /// The constraints, including nonnegativity, have no common solution.
    Infeasible,
    /// The feasible region contains a ray along which the objective improves
    /// without bound. Every `point + t · ray` for `t ≥ 0` is feasible.
    Unbounded {
        /// A feasible assignment.
        point: Vec<Rational>,
        /// A feasible direction with strictly improving objective.
        ray: Vec<Rational>,
    },
}

/// A rational linear objective and constraints on nonnegative variables.
/// Instances can be extended and solved repeatedly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearProgram {
    objective: Vec<Rational>,
    constraints: Vec<(Vec<Rational>, Relation, Rational)>,
}

impl LinearProgram {
    /// Creates a problem with one nonnegative variable per objective
    /// coefficient and no additional constraints.
    pub fn new(objective: Vec<Rational>) -> Self {
        Self {
            objective,
            constraints: Vec::new(),
        }
    }

    /// Returns objective coefficients in variable order.
    pub fn objective(&self) -> &[Rational] {
        &self.objective
    }

    /// Returns the constraints in insertion order, normalized to nonnegative
    /// right-hand sides by reversing the relation and signs when needed.
    pub fn constraints(&self) -> &[(Vec<Rational>, Relation, Rational)] {
        &self.constraints
    }

    /// Appends the constraint `coefficients · x (relation) rhs`. Panics if
    /// the number of coefficients differs from the objective length.
    pub fn add_constraint(
        &mut self,
        mut coefficients: Vec<Rational>,
        mut relation: Relation,
        mut rhs: Rational,
    ) {
        assert_eq!(
            coefficients.len(),
            self.objective.len(),
            "LinearProgram: wrong number of coefficients"
        );
        // Normalizing the sign gives an initially feasible artificial basis.
        if rhs.is_negative() {
            for c in &mut coefficients {
                *c = c.neg();
            }
            relation = relation.reversed();
            rhs = rhs.neg();
        }
        self.constraints.push((coefficients, relation, rhs));
    }

    /// Maximizes the objective over all feasible assignments.
    pub fn maximize(&self) -> LpResult {
        self.solve(false)
    }

    /// Minimizes the objective over all feasible assignments.
    pub fn minimize(&self) -> LpResult {
        self.solve(true)
    }

    fn solve(&self, minimize: bool) -> LpResult {
        let n = self.objective.len();
        let mut tab = Tableau::new(self);
        if !tab.find_feasible() {
            return LpResult::Infeasible;
        }
        // The objective row represents z - c·x = 0 for maximization.
        tab.objective.fill(Rational::ZERO);
        for (cost, c) in tab.objective[1..].iter_mut().zip(&self.objective) {
            *cost = if minimize { c.clone() } else { c.neg() };
        }
        let unbounded = tab.optimize();
        let mut solution = vec![Rational::ZERO; n];
        for (&basic, row) in tab.basis.iter().zip(&tab.rows) {
            if basic <= n {
                solution[basic - 1] = row[0].clone();
            }
        }
        if let Some(enter) = unbounded {
            // Increase the entering variable at unit speed. All basic values
            // move by -column[enter], nonnegative since there was no blocker.
            let mut ray = vec![Rational::ZERO; n];
            if enter <= n {
                ray[enter - 1] = Rational::ONE;
            }
            for (&basic, row) in tab.basis.iter().zip(&tab.rows) {
                if basic <= n {
                    ray[basic - 1] = row[enter].neg();
                }
            }
            return LpResult::Unbounded {
                point: solution,
                ray,
            };
        }
        let value = if minimize {
            tab.objective[0].neg()
        } else {
            tab.objective[0].clone()
        };
        LpResult::Optimal { solution, value }
    }
}

/// Maximizes `c·x` subject to `Ax ≤ b` and `x ≥ 0`. Panics if the number
/// of rows does not equal `b.len()` or the number of columns does not
/// equal `c.len()`. Negative right-hand sides are supported.
pub fn simplex(a: &Matrix<Rational>, b: &[Rational], c: &[Rational]) -> LpResult {
    assert_eq!(
        a.rows(),
        b.len(),
        "simplex: right-hand side length mismatch"
    );
    assert_eq!(a.cols(), c.len(), "simplex: objective length mismatch");
    let mut problem = LinearProgram::new(c.to_vec());
    for (i, rhs) in b.iter().enumerate() {
        let start = i * a.cols();
        let row = a.as_slice()[start..start + a.cols()].to_vec();
        problem.add_constraint(row, Relation::Le, rhs.clone());
    }
    problem.maximize()
}

// Column 0 holds right-hand sides. Original variables, slacks/surplus
// variables and artificial variables occupy consecutive blocks after it.
struct Tableau {
    rows: Vec<Vec<Rational>>,
    basis: Vec<usize>,
    objective: Vec<Rational>,
    first_artificial: usize,
}

impl Tableau {
    fn new(problem: &LinearProgram) -> Self {
        let m = problem.constraints.len();
        let mut slack = 1 + problem.objective.len();
        let first_artificial = slack
            + problem
                .constraints
                .iter()
                .filter(|(_, rel, _)| *rel != Relation::Eq)
                .count();
        let width = first_artificial
            + problem
                .constraints
                .iter()
                .filter(|(_, rel, _)| *rel != Relation::Le)
                .count();
        let mut art = first_artificial;
        let mut rows = Vec::with_capacity(m);
        let mut basis = Vec::with_capacity(m);
        for (coeff, rel, rhs) in &problem.constraints {
            let mut row = vec![Rational::ZERO; width];
            row[0] = rhs.clone();
            row[1..1 + coeff.len()].clone_from_slice(coeff);
            if *rel != Relation::Eq {
                row[slack] = if *rel == Relation::Le {
                    Rational::ONE
                } else {
                    Rational::MINUS_ONE
                };
                if *rel == Relation::Le {
                    basis.push(slack);
                }
                slack += 1;
            }
            if *rel != Relation::Le {
                row[art] = Rational::ONE;
                basis.push(art);
                art += 1;
            }
            rows.push(row);
        }
        Self {
            rows,
            basis,
            objective: vec![Rational::ZERO; width],
            first_artificial,
        }
    }

    fn find_feasible(&mut self) -> bool {
        let end = self.first_artificial;
        if end == self.objective.len() {
            return true;
        }
        // Maximize minus the sum of the artificial variables. A feasible
        // solution of the original system exists exactly at objective zero.
        self.objective[end..].fill(Rational::ONE);
        let unbounded = self.optimize();
        debug_assert!(unbounded.is_none());
        if !self.objective[0].is_zero() {
            return false;
        }

        // A basic artificial variable may still be present at value zero.
        // Exchange it in a degenerate pivot, or remove a redundant row.
        let mut i = 0;
        while i < self.rows.len() {
            if self.basis[i] >= end {
                if let Some(col) = (1..end).find(|&j| !self.rows[i][j].is_zero()) {
                    self.pivot(i, col);
                } else {
                    self.rows.swap_remove(i);
                    self.basis.swap_remove(i);
                    continue;
                }
            }
            i += 1;
        }
        for row in &mut self.rows {
            row.truncate(end);
        }
        self.objective.truncate(end);
        true
    }

    /// Canonicalizes the objective, then pivots until optimal or unbounded.
    /// Returns the improving column in the unbounded case.
    fn optimize(&mut self) -> Option<usize> {
        for (&basic, row) in self.basis.iter().zip(&self.rows) {
            eliminate(&mut self.objective, row, basic);
        }
        loop {
            // Bland's rule picks the lowest eligible variable index both
            // for entry and for ties in the minimum-ratio test.
            let col = (1..self.objective.len()).find(|&j| self.objective[j].is_negative())?;
            let leave = self
                .rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row[col].is_positive())
                .map(|(i, row)| (row[0].div(&row[col]), self.basis[i], i))
                .min();
            let Some((_, _, i)) = leave else {
                return Some(col);
            };
            self.pivot(i, col);
        }
    }

    fn pivot(&mut self, index: usize, col: usize) {
        let mut pivot = core::mem::take(&mut self.rows[index]);
        let divisor = pivot[col].clone();
        if !divisor.is_one() {
            for c in &mut pivot {
                if !c.is_zero() {
                    *c = c.div(&divisor);
                }
            }
        }
        for (i, row) in self.rows.iter_mut().enumerate() {
            if i != index {
                eliminate(row, &pivot, col);
            }
        }
        eliminate(&mut self.objective, &pivot, col);
        self.rows[index] = pivot;
        self.basis[index] = col;
    }
}

/// Subtract a multiple of a normalized pivot row to cancel one column.
fn eliminate(row: &mut [Rational], pivot: &[Rational], col: usize) {
    if row[col].is_zero() {
        return;
    }
    let factor = row[col].clone();
    for (a, b) in row.iter_mut().zip(pivot) {
        if !b.is_zero() {
            a.submul(&factor, b);
        }
    }
}
