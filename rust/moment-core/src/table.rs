//! Serving table: one row per gene, columns `moment_source_<head>` (curated / predicted) and `moment_value_<head>`.
use std::collections::HashMap;
use std::fs;

pub struct Table {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    col: HashMap<String, usize>,
    by_hgnc: HashMap<String, usize>,
    by_ensembl: HashMap<String, usize>,
    by_symbol: HashMap<String, usize>,
}

pub struct Value {
    pub source: String,
    pub value: f64,
}

fn parse_f64(s: &str) -> f64 {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("nan") {
        f64::NAN
    } else {
        t.parse::<f64>().unwrap_or(f64::NAN)
    }
}

impl Table {
    /// Read a tab-separated table with a header line.
    pub fn from_tsv(path: &str) -> Result<Table, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
        let mut lines = text.lines();
        let head = lines.next().ok_or("empty table")?;
        let columns: Vec<String> = head.split('\t').map(|s| s.to_string()).collect();
        let col: HashMap<String, usize> = columns.iter().cloned().enumerate().map(|(i, c)| (c, i)).collect();
        let rows: Vec<Vec<String>> = lines.filter(|l| !l.is_empty()).map(|l| l.split('\t').map(|s| s.to_string()).collect()).collect();
        let mut t = Table { columns, rows, col, by_hgnc: HashMap::new(), by_ensembl: HashMap::new(), by_symbol: HashMap::new() };
        let (h, e, s) = (t.col.get("hgnc").copied(), t.col.get("ensembl_gene_id").copied(), t.col.get("symbol").copied());
        for (i, r) in t.rows.iter().enumerate() {
            if let Some(j) = h { t.by_hgnc.insert(r[j].to_uppercase(), i); }
            if let Some(j) = e { if !r[j].is_empty() { t.by_ensembl.insert(r[j].to_uppercase(), i); } }
            if let Some(j) = s { if !r[j].is_empty() { t.by_symbol.insert(r[j].to_uppercase(), i); } }
        }
        Ok(t)
    }

    /// Find a gene by HGNC id ("HGNC:123"), Ensembl gene id (version ignored) or approved symbol.
    pub fn find(&self, key: &str) -> Option<usize> {
        let k = key.trim().to_uppercase();
        if let Some(&i) = self.by_hgnc.get(&k) { return Some(i); }
        let base = k.split('.').next().unwrap_or(&k).to_string();
        if let Some(&i) = self.by_ensembl.get(&base) { return Some(i); }
        self.by_symbol.get(&k).copied()
    }

    /// Curated or predicted value of one question ("head", e.g. "moi_ad") for a row.
    pub fn value(&self, row: usize, head: &str) -> Result<Value, String> {
        let (cs, cv) = (format!("moment_source_{}", head), format!("moment_value_{}", head));
        let (is, iv) = (*self.col.get(&cs).ok_or(format!("no column {}", cs))?, *self.col.get(&cv).ok_or(format!("no column {}", cv))?);
        Ok(Value { source: self.rows[row][is].clone(), value: parse_f64(&self.rows[row][iv]) })
    }
}
