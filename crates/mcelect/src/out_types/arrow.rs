// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! Arrow serialization of the output rows, behind the `batch` feature.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{FieldRef, Schema};
use serde_arrow::schema::{SchemaLike, TracingOptions};
use serde_json::json;

use super::{CommitteeResult, ElectorateInfo, ExperimentResult};

impl ExperimentResult {
    /// The Arrow fields for the output columns, inferred from a batch of results.
    ///
    /// Uses the data (not just the type) so that `methods` becomes a struct with
    /// one field per method and the optional consideration columns take the inner
    /// type from whichever results carry them. The per-candidate columns are
    /// pinned to `FixedSizeList` of the candidate count (`cov_matrix` keeps a
    /// ragged inner list since it is lower-triangular).
    pub fn arrow_fields(results: &[ExperimentResult]) -> Vec<FieldRef> {
        assert!(
            !results.is_empty(),
            "cannot derive a schema from zero results"
        );
        let ncand = results[0].cand_regret.len();
        let positions_dim = |pick: fn(&ExperimentResult) -> Option<&Vec<Vec<f64>>>| {
            results
                .iter()
                .find_map(pick)
                .map(|rows| rows.first().map_or(0, Vec::len))
        };

        let mut fixed = vec![
            fixed_list("cand_regret", "F64", ncand, false),
            fixed_list("in_smith", "Bool", ncand, false),
            cov_matrix_field("cov_matrix", ncand),
        ];
        if results[0].likability.is_some() {
            fixed.push(fixed_list("likability", "F64", ncand, true));
        }
        if let Some(dim) = positions_dim(|r| r.issues.as_ref()) {
            fixed.push(matrix_field("issues", ncand, dim));
        }
        if let Some(dim) = positions_dim(|r| r.electorate.as_ref().map(|fact| &fact.positions)) {
            fixed.push(matrix_field("electorate.positions", ncand, dim));
            fixed.push(fixed_list("electorate.faction", "U32", ncand, false));
            fixed.push(fixed_list(
                "electorate.in_group_likability",
                "F64",
                ncand,
                false,
            ));
            let nfactions = factions_count(results.iter().map(|r| r.electorate.as_ref()));
            fixed.push(fixed_list(
                "electorate.faction_voters",
                "U32",
                nfactions,
                false,
            ));
        }

        if let Some(utility) = &results[0].faction_utility {
            fixed.push(matrix_field("faction_utility", utility.len(), ncand));
        }

        let opts = apply_overwrites(tracing_options(), fixed);

        Vec::<FieldRef>::from_samples(results, opts)
            .expect("ExperimentResult maps to an Arrow schema")
    }

    /// Serialize a slice of trial results into one Arrow `RecordBatch`.
    pub fn to_record_batch(results: &[ExperimentResult]) -> RecordBatch {
        let fields = Self::arrow_fields(results);
        let columns =
            serde_arrow::to_arrow(&fields, results).expect("trial results serialize to Arrow");
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }
}

impl CommitteeResult {
    /// The Arrow fields for the output columns, inferred from a batch of
    /// results. See [`ExperimentResult::arrow_fields`] -- the candidate-level
    /// columns work identically here; the difference is `methods`, where each
    /// method's `winners` list is pinned to a `FixedSizeList` of that method's
    /// committee size.
    pub fn arrow_fields(results: &[CommitteeResult]) -> Vec<FieldRef> {
        assert!(
            !results.is_empty(),
            "cannot derive a schema from zero results"
        );
        let ncand = results[0].cand_regret.len();
        let positions_dim = |pick: fn(&CommitteeResult) -> Option<&Vec<Vec<f64>>>| {
            results
                .iter()
                .find_map(pick)
                .map(|rows| rows.first().map_or(0, Vec::len))
        };

        let mut fixed = vec![
            fixed_list("cand_regret", "F64", ncand, false),
            fixed_list("in_smith", "Bool", ncand, false),
            cov_matrix_field("cov_matrix", ncand),
        ];
        if results[0].likability.is_some() {
            fixed.push(fixed_list("likability", "F64", ncand, true));
        }
        if let Some(dim) = positions_dim(|r| r.issues.as_ref()) {
            fixed.push(matrix_field("issues", ncand, dim));
        }
        if let Some(dim) = positions_dim(|r| r.electorate.as_ref().map(|e| &e.positions)) {
            fixed.push(matrix_field("electorate.positions", ncand, dim));
            fixed.push(fixed_list("electorate.faction", "U32", ncand, false));
            fixed.push(fixed_list(
                "electorate.in_group_likability",
                "F64",
                ncand,
                false,
            ));
            let nfactions = factions_count(results.iter().map(|r| r.electorate.as_ref()));
            fixed.push(fixed_list(
                "electorate.faction_voters",
                "U32",
                nfactions,
                false,
            ));
        }
        // Each committee method's `winners` list is fixed at its committee size.
        for (colname, result) in &results[0].methods {
            fixed.push(fixed_list(
                &format!("methods.{colname}.winners"),
                "U32",
                result.winners.len(),
                false,
            ));
        }

        if let Some(utility) = &results[0].faction_utility {
            fixed.push(matrix_field("faction_utility", utility.len(), ncand));
        }

        let opts = apply_overwrites(tracing_options(), fixed);

        Vec::<FieldRef>::from_samples(results, opts)
            .expect("CommitteeResult maps to an Arrow schema")
    }

    /// Serialize a slice of trial results into one Arrow `RecordBatch`.
    pub fn to_record_batch(results: &[CommitteeResult]) -> RecordBatch {
        let fields = Self::arrow_fields(results);
        let columns =
            serde_arrow::to_arrow(&fields, results).expect("trial results serialize to Arrow");
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }
}

/// Register each entry's schema `overwrite`, using its `name` (a possibly
/// dotted path into nested structs/maps, e.g. `"electorate.positions"`) as the
/// overwrite path, and the path's final segment as the field's own name (what
/// the parent structure actually calls it).
fn apply_overwrites(mut opts: TracingOptions, fixed: Vec<serde_json::Value>) -> TracingOptions {
    for mut field in fixed {
        let path = field["name"]
            .as_str()
            .expect("overwrite has a name")
            .to_owned();
        let name = path.split('.').next_back().unwrap();
        if name != path {
            *field.get_mut("name").unwrap() = json!(name);
        }
        opts = opts
            .overwrite(&path, field)
            .expect("valid schema overwrite");
    }
    opts
}

fn tracing_options() -> TracingOptions {
    TracingOptions::default()
        // Trace `methods` (a BTreeMap) as a struct keyed by method column name.
        .map_as_struct(true)
        // An absent consideration column serializes as all-null.
        .allow_null_fields(true)
        // Prefer the conventional 32-bit-offset List / Utf8 over the "large" forms.
        .sequence_as_large_list(false)
        .strings_as_large_utf8(false)
}

/// The number of factions, from the first result with electorate info: the
/// length of every `faction_voters`, fixed by the config.
fn factions_count<'a>(mut electorates: impl Iterator<Item = Option<&'a ElectorateInfo>>) -> usize {
    electorates
        .find_map(|e| e.map(|e| e.faction_voters.len()))
        .unwrap_or(0)
}

fn f64_element() -> serde_json::Value {
    json!({"name": "element", "data_type": "F64", "nullable": false})
}

/// `FixedSizeList<T>[n]` for a primitive element type (`"F64"`, `"Bool"`, ...).
fn fixed_list(name: &str, element_type: &str, n: usize, nullable: bool) -> serde_json::Value {
    json!({
        "name": name,
        "data_type": format!("FixedSizeList({n})"),
        "nullable": nullable,
        "children": [{"name": "element", "data_type": element_type, "nullable": false}],
    })
}

/// `FixedSizeList<FixedSizeList<F64>[ncols]>[nrows]`, nullable at the outer
/// level. Used for the candidates' positions (`issues`, `electorate`) and for
/// `faction_utility`.
fn matrix_field(name: &str, nrows: usize, ncols: usize) -> serde_json::Value {
    json!({
        "name": name,
        "data_type": format!("FixedSizeList({nrows})"),
        "nullable": true,
        "children": [{
            "name": "element",
            "data_type": format!("FixedSizeList({ncols})"),
            "nullable": false,
            "children": [f64_element()],
        }],
    })
}

/// `FixedSizeList<List<F64>>[ncand]` -- outer fixed, inner ragged (triangular).
fn cov_matrix_field(name: &str, ncand: usize) -> serde_json::Value {
    json!({
        "name": name,
        "data_type": format!("FixedSizeList({ncand})"),
        "nullable": false,
        "children": [{
            "name": "element",
            "data_type": "List",
            "nullable": false,
            "children": [f64_element()],
        }],
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::out_types::*;
    use arrow_array::Array;
    use arrow_array::cast::AsArray;

    fn method(winner: u32, regret: f64) -> MethodResult {
        MethodResult { winner, regret }
    }

    fn sample(num_smith: u32, with_issues: bool) -> ExperimentResult {
        ExperimentResult {
            ideal_cand: 0,
            cand_regret: vec![0.0, 1.0, 2.5],
            likability: Some(vec![0.3, 0.1, 0.2]),
            issues: with_issues.then(|| vec![vec![0.0, 1.0], vec![-1.0, 0.5], vec![2.0, -2.0]]),
            electorate: None,
            faction_utility: None,
            cov_matrix: vec![vec![1.0], vec![0.2, 1.5], vec![-0.1, 0.3, 2.0]],
            num_smith,
            in_smith: vec![true, false, false],
            methods: BTreeMap::from([
                ("pl_h".to_string(), method(0, 0.0)),
                ("irv_h".to_string(), method(2, 2.5)),
            ]),
        }
    }

    fn sample_with_electorate(num_smith: u32) -> ExperimentResult {
        ExperimentResult {
            electorate: Some(ElectorateInfo {
                positions: vec![vec![0.1, 0.2], vec![-0.3, 0.4], vec![1.0, -1.0]],
                faction: vec![0, 1, 0],
                in_group_likability: vec![0.5, 0.0, 0.25],
                faction_voters: vec![12, 7],
            }),
            ..sample(num_smith, true)
        }
    }

    #[test]
    fn to_record_batch_has_a_column_per_field_and_a_row_per_result() {
        let results = [sample(1, true), sample(3, true)];
        let batch = ExperimentResult::to_record_batch(&results);

        assert_eq!(batch.num_rows(), 2);
        let schema = batch.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            [
                "ideal_cand",
                "cand_regret",
                "likability",
                "issues",
                "electorate",
                "cov_matrix",
                "num_smith",
                "in_smith",
                "methods",
            ]
        );

        let num_smith = batch
            .column_by_name("num_smith")
            .unwrap()
            .as_primitive::<arrow_array::types::UInt32Type>();
        assert_eq!(num_smith.values(), &[1, 3]);
    }

    #[test]
    fn per_candidate_columns_are_fixed_size_lists() {
        use arrow_schema::DataType;

        let batch = ExperimentResult::to_record_batch(&[sample(1, true), sample(2, true)]);
        let dt = |name: &str| batch.column_by_name(name).unwrap().data_type().clone();

        // 3 candidates in `sample`, Issues has 2 axes.
        assert!(matches!(dt("cand_regret"), DataType::FixedSizeList(_, 3)));
        assert!(matches!(dt("likability"), DataType::FixedSizeList(_, 3)));
        match dt("issues") {
            DataType::FixedSizeList(inner, 3) => {
                assert!(matches!(inner.data_type(), DataType::FixedSizeList(_, 2)));
            }
            other => panic!("issues: {other:?}"),
        }
        // cov_matrix: outer fixed (one row per candidate), inner ragged.
        match dt("cov_matrix") {
            DataType::FixedSizeList(inner, 3) => {
                assert!(matches!(inner.data_type(), DataType::List(_)));
            }
            other => panic!("cov_matrix: {other:?}"),
        }
        assert!(matches!(dt("in_smith"), DataType::FixedSizeList(_, 3)));

        // The data still reads back correctly through the fixed layout.
        let cand_regret = batch
            .column_by_name("cand_regret")
            .unwrap()
            .as_fixed_size_list();
        let row0 = cand_regret.value(0);
        assert_eq!(
            row0.as_primitive::<arrow_array::types::Float64Type>()
                .values(),
            &[0.0, 1.0, 2.5]
        );
    }

    #[test]
    fn methods_becomes_a_struct_keyed_by_method_name() {
        let batch = ExperimentResult::to_record_batch(&[sample(1, true)]);
        let methods = batch.column_by_name("methods").unwrap().as_struct();
        // BTreeMap key order.
        let fields: Vec<&str> = methods.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(fields, ["irv_h", "pl_h"]);

        let irv = methods.column_by_name("irv_h").unwrap().as_struct();
        let winner = irv
            .column_by_name("winner")
            .unwrap()
            .as_primitive::<arrow_array::types::UInt32Type>();
        assert_eq!(winner.values(), &[2]);
    }

    #[test]
    fn absent_consideration_still_produces_a_readable_column() {
        // No result carries `issues` or `electorate`; both columns must still
        // exist, one entry per row, and hold no data (serde_arrow traces them
        // as the Null type).
        let results = [sample(1, false), sample(2, false)];
        let batch = ExperimentResult::to_record_batch(&results);
        for name in ["issues", "electorate"] {
            let column = batch.column_by_name(name).unwrap();
            assert_eq!(column.len(), 2, "{name}");
            assert_eq!(column.data_type(), &arrow_schema::DataType::Null, "{name}");
        }
    }

    #[test]
    fn electorate_becomes_a_struct_of_fixed_size_lists() {
        use arrow_schema::DataType;

        let batch = ExperimentResult::to_record_batch(&[
            sample_with_electorate(1),
            sample_with_electorate(2),
        ]);

        let electorate = batch.column_by_name("electorate").unwrap().as_struct();
        let field_names: Vec<&str> = electorate
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(
            field_names,
            [
                "positions",
                "faction",
                "in_group_likability",
                "faction_voters"
            ]
        );

        // 3 candidates (from `sample`), positions have 2 coordinates each.
        match electorate.column_by_name("positions").unwrap().data_type() {
            DataType::FixedSizeList(inner, 3) => {
                assert!(matches!(inner.data_type(), DataType::FixedSizeList(_, 2)));
            }
            other => panic!("positions: {other:?}"),
        }
        assert!(matches!(
            electorate.column_by_name("faction").unwrap().data_type(),
            DataType::FixedSizeList(_, 3)
        ));
        assert!(matches!(
            electorate
                .column_by_name("in_group_likability")
                .unwrap()
                .data_type(),
            DataType::FixedSizeList(_, 3)
        ));

        // One count per faction (2 in `sample_with_electorate`), not per candidate.
        let faction_voters = electorate
            .column_by_name("faction_voters")
            .unwrap()
            .as_fixed_size_list();
        assert_eq!(faction_voters.value_length(), 2);
        assert_eq!(
            faction_voters
                .value(1)
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &[12, 7]
        );

        // The data still reads back correctly through the fixed layout.
        let faction = electorate
            .column_by_name("faction")
            .unwrap()
            .as_fixed_size_list();
        let row0_factions = faction.value(0);
        assert_eq!(
            row0_factions
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &[0, 1, 0]
        );

        let positions = electorate
            .column_by_name("positions")
            .unwrap()
            .as_fixed_size_list();
        let cand1_coords = positions.value(0).as_fixed_size_list().value(1);
        assert_eq!(
            cand1_coords
                .as_primitive::<arrow_array::types::Float64Type>()
                .values(),
            &[-0.3, 0.4]
        );
    }

    /// One row per faction, one column per candidate, and no such column at all
    /// when voters are undivided (as the tests of column names check).
    #[test]
    fn faction_utility_is_a_fixed_size_matrix() {
        use arrow_schema::DataType;

        // The second faction has no voters in this trial.
        let utility = vec![vec![0.5, 0.4, 0.1], vec![f64::NAN; 3]];
        let batch = ExperimentResult::to_record_batch(&[ExperimentResult {
            faction_utility: Some(utility),
            ..sample_with_electorate(1)
        }]);
        let column = batch.column_by_name("faction_utility").unwrap();
        match column.data_type() {
            DataType::FixedSizeList(inner, 2) => {
                assert!(matches!(inner.data_type(), DataType::FixedSizeList(_, 3)));
            }
            other => panic!("faction_utility: {other:?}"),
        }
        let rows = column.as_fixed_size_list().value(0);
        let row = |i| {
            let row = rows.as_fixed_size_list().value(i);
            row.as_primitive::<arrow_array::types::Float64Type>()
                .values()
                .to_vec()
        };
        assert_eq!(row(0), [0.5, 0.4, 0.1]);
        assert!(row(1).iter().all(|u| u.is_nan()));
    }

    fn committee_sample(regret: f64) -> CommitteeResult {
        CommitteeResult {
            cand_regret: vec![0.0, 1.0, 2.5],
            likability: None,
            issues: None,
            electorate: None,
            faction_utility: None,
            cov_matrix: vec![vec![1.0], vec![0.2, 1.5], vec![-0.1, 0.3, 2.0]],
            num_smith: 1,
            in_smith: vec![true, false, false],
            methods: BTreeMap::from([
                (
                    "rrv_25_h".to_string(),
                    CommitteeMethodResult {
                        winners: vec![0, 2],
                        regret,
                        welfare: None,
                    },
                ),
                (
                    "pltn".to_string(),
                    CommitteeMethodResult {
                        winners: vec![1, 0],
                        regret: regret + 1.0,
                        welfare: None,
                    },
                ),
            ]),
            welfare: None,
        }
    }

    #[test]
    fn committee_result_has_a_fixed_size_winners_list_per_method() {
        use arrow_schema::DataType;

        let batch =
            CommitteeResult::to_record_batch(&[committee_sample(0.1), committee_sample(0.2)]);
        assert_eq!(batch.num_rows(), 2);

        let schema = batch.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            [
                "cand_regret",
                "likability",
                "issues",
                "electorate",
                "cov_matrix",
                "num_smith",
                "in_smith",
                "methods",
            ]
        );

        let methods = batch.column_by_name("methods").unwrap().as_struct();
        let method_names: Vec<&str> = methods.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(method_names, ["pltn", "rrv_25_h"]); // BTreeMap key order

        // Each method's committee size can differ; each is still a FixedSizeList.
        let rrv = methods.column_by_name("rrv_25_h").unwrap().as_struct();
        assert!(matches!(
            rrv.column_by_name("winners").unwrap().data_type(),
            DataType::FixedSizeList(_, 2)
        ));

        // The data reads back correctly through the fixed layout.
        let winners = rrv
            .column_by_name("winners")
            .unwrap()
            .as_fixed_size_list()
            .value(0);
        assert_eq!(
            winners
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &[0, 2]
        );

        let regret = rrv
            .column_by_name("regret")
            .unwrap()
            .as_primitive::<arrow_array::types::Float64Type>();
        assert_eq!(regret.values(), &[0.1, 0.2]);
    }
}
