//! moment-rs: lookup, topology and compare. Std only.
use moment_core::{graph, table};
use std::collections::HashMap;
use std::fs;
use std::process::exit;

fn read_lines(path: &str) -> Vec<String> {
    fs::read_to_string(path).unwrap_or_else(|e| { eprintln!("{}: {}", path, e); exit(2) }).lines().map(|s| s.to_string()).collect()
}

fn fmt(v: f64) -> String { if v.is_nan() { "NaN".to_string() } else { format!("{}", v) } }

/// lookup <served.tsv> <queries.tsv>  (queries: key<TAB>head)  ->  key head source value
fn lookup(args: &[String]) {
    let t = table::Table::from_tsv(&args[0]).unwrap_or_else(|e| { eprintln!("{}", e); exit(2) });
    println!("key\thead\tsource\tvalue");
    for l in read_lines(&args[1]).iter().skip(1).filter(|l| !l.is_empty()) {
        let p: Vec<&str> = l.split('\t').collect();
        match t.find(p[0]) {
            None => println!("{}\t{}\tnot_found\tNaN", p[0], p[1]),
            Some(i) => match t.value(i, p[1]) {
                Ok(v) => println!("{}\t{}\t{}\t{}", p[0], p[1], v.source, fmt(v.value)),
                Err(e) => { eprintln!("{}", e); exit(2) }
            },
        }
    }
}

/// topology <nodes.txt> <edges_all.tsv> <edges_physical.tsv>  (edges: a<TAB>b)
fn topology(args: &[String]) {
    let names: Vec<String> = read_lines(&args[0]).into_iter().filter(|l| !l.is_empty()).collect();
    let edges = |path: &str| -> Vec<(String, String)> {
        read_lines(path).iter().filter(|l| !l.is_empty()).map(|l| { let p: Vec<&str> = l.split('\t').collect(); (p[0].to_string(), p[1].to_string()) }).collect()
    };
    let all = graph::Graph::from_edges(&names, &edges(&args[1]));
    let phys = graph::Graph::from_edges(&names, &edges(&args[2]));
    println!("node\tppi_physical_log1p_degree\tppi_clustering\tppi_mean_neighbour_log_degree");
    for f in graph::topology_basic(&all, &phys) {
        println!("{}\t{}\t{}\t{}", f.name, fmt(f.physical_log1p_degree), fmt(f.clustering), fmt(f.mean_neighbour_log_degree));
    }
}

/// compare <got.tsv> <expected.tsv> <n_key_columns>: numeric columns within 1e-9, text equal; exit 1 on the first mismatch.
fn compare(args: &[String]) {
    let nk: usize = args[2].parse().unwrap_or(1);
    let (g, e) = (read_lines(&args[0]), read_lines(&args[1]));
    let hdr: Vec<&str> = e[0].split('\t').collect();
    let got: HashMap<String, Vec<&str>> = g.iter().skip(1).filter(|l| !l.is_empty()).map(|l| { let p: Vec<&str> = l.split('\t').collect(); (p[..nk].join("\t"), p) }).collect();
    let mut n = 0usize;
    for l in e.iter().skip(1).filter(|l| !l.is_empty()) {
        let p: Vec<&str> = l.split('\t').collect();
        let key = p[..nk].join("\t");
        let Some(q) = got.get(&key) else { println!("MISMATCH row [{}]: missing in the Rust output", key); exit(1) };
        for c in nk..p.len() {
            let (a, b) = (q[c], p[c]);
            let ok = match (a.parse::<f64>(), b.parse::<f64>()) {
                (Ok(x), Ok(y)) => (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-9,
                _ => a == b,
            };
            if !ok { println!("MISMATCH row [{}] column {}: rust {} vs python {}", key, hdr[c], a, b); exit(1) }
        }
        n += 1;
    }
    println!("OK: {} rows, all columns within 1e-9", n);
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("lookup") if a.len() == 3 => lookup(&a[1..]),
        Some("topology") if a.len() == 4 => topology(&a[1..]),
        Some("compare") if a.len() == 4 => compare(&a[1..]),
        _ => { eprintln!("usage: moment-rs lookup <served.tsv> <queries.tsv> | topology <nodes> <edges_all> <edges_physical> | compare <got> <expected> <n_key_columns>"); exit(2) }
    }
}
