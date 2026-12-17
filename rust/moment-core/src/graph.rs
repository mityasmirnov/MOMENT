//! Undirected, unweighted, simple graph and the three per-node features of `topology_basic`.
use std::collections::{HashMap, HashSet};

pub struct Graph {
    pub names: Vec<String>,
    adj: Vec<HashSet<usize>>,
}

pub struct NodeFeatures {
    pub name: String,
    pub physical_log1p_degree: f64,
    pub clustering: f64,
    pub mean_neighbour_log_degree: f64,
}

impl Graph {
    /// Build from an edge list; self loops and repeated or reversed edges are dropped (as in the Python reference).
    pub fn from_edges(names: &[String], edges: &[(String, String)]) -> Graph {
        let idx: HashMap<&str, usize> = names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        let mut adj = vec![HashSet::new(); names.len()];
        for (a, b) in edges {
            if let (Some(&i), Some(&j)) = (idx.get(a.as_str()), idx.get(b.as_str())) {
                if i != j { adj[i].insert(j); adj[j].insert(i); }
            }
        }
        Graph { names: names.to_vec(), adj }
    }

    pub fn degree(&self, i: usize) -> usize { self.adj[i].len() }

    /// Triangles through node i.
    fn triangles(&self, i: usize) -> usize {
        let nb: Vec<usize> = self.adj[i].iter().copied().collect();
        let mut t = 0;
        for (x, &a) in nb.iter().enumerate() {
            for &b in &nb[x + 1..] { if self.adj[a].contains(&b) { t += 1; } }
        }
        t
    }
}

/// Features for every node of `all`, with `physical` giving the degree of the physical network (same node names).
pub fn topology_basic(all: &Graph, physical: &Graph) -> Vec<NodeFeatures> {
    (0..all.names.len()).map(|i| {
        let k = all.degree(i) as f64;
        let clustering = if k >= 2.0 { all.triangles(i) as f64 / (k * (k - 1.0) / 2.0) } else { f64::NAN };
        let sum_nb: f64 = all.adj[i].iter().map(|&j| all.degree(j) as f64).sum();
        let mean_nb = if k > 0.0 { (sum_nb / k).ln_1p() } else { f64::NAN };
        NodeFeatures { name: all.names[i].clone(), physical_log1p_degree: (physical.degree(i) as f64).ln_1p(), clustering, mean_neighbour_log_degree: mean_nb }
    }).collect()
}
