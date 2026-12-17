//! MOMENT core (std only): gene lookup in the serving table and exact graph features.
//!
//! The Python implementation is the reference. `table` reproduces its served values; `graph` reproduces
//! `moment.feature_table.topology_basic`.
pub mod graph;
pub mod table;
