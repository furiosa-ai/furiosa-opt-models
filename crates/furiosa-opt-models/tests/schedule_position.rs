use furiosa_opt_models::models::qwen3::quote_qwen3_8b;
use furiosa_opt_models::ops::method::Tdma;
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::ops::transfer::Transfer;
use furiosa_opt_models::schedule::eval::Eval;
use furiosa_opt_models::schedule::position::{IdxExpr, Range};
use furiosa_opt_models::schedule::quote::{Arg, AxisSpec, Param, Quote, ScheduleIr, Stmt};
use furiosa_opt_models::schedule::sequencer::{Layer, OpArg, OpId, Row, Sequencer, Tile};
use furiosa_opt_std::prelude::*;

axes![TestCap = 1024, TestTile = 64, TestWidth = 128];

type RowsHbm = HbmTensor<bf16, m![1], m![TestCap, TestWidth]>;
type TileDm64 = DmTensor<bf16, m![1], m![1], m![1], m![TestTile, TestWidth]>;
type RotHbm = HbmTensor<bf16, m![1], m![TestCap, TestWidth]>;

/// Tiled `Range<Tile<Row, 64>>` endpoints evaluate in tile units `0..ceil(rows / 64)` without underflow.
#[test]
fn tiled_row_range_evaluates_in_tile_units() {
    let cases = [
        (1024usize, 16usize, 15usize),
        (128, 2, 1),
        (65, 2, 1),
        (64, 1, 0),
        (1, 1, 0),
        (0, 0, 0),
    ];
    for (rows, expected_len, expected_last) in cases {
        let untiled = Range::<Row>::new(rows);
        let direct = Range::<Tile<Row, 64>>::new(rows);
        let projected = untiled.tiled::<64>();
        assert_eq!(direct, projected, "rows={rows}");
        assert_eq!(untiled.len(), rows, "rows={rows}");
        assert_eq!(
            OpArg::<Eval<'_>>::into_raw(untiled.end),
            rows,
            "rows={rows}"
        );
        assert_eq!(direct.start.value(), 0, "rows={rows}");
        assert_eq!((direct.start + 1).value(), 1, "rows={rows}");
        assert_eq!(direct.len(), expected_len, "rows={rows}");
        assert_eq!((direct.end - 1).value(), expected_last, "rows={rows}");
        assert_eq!(
            OpArg::<Eval<'_>>::into_raw(projected.end - 1),
            expected_last,
            "rows={rows}"
        );
    }
}

/// Untiled `Range<Layer>` endpoints evaluate in raw layer units `0..layers`.
#[test]
fn untiled_layer_range_evaluates_in_layer_units() {
    let layers = Range::<Layer>::new(36);
    assert_eq!(layers.start.value(), 0);
    assert_eq!((layers.start + 1).value(), 1);
    assert_eq!(layers.len(), 36);
    assert_eq!((layers.end - 1).value(), 35);
    assert_eq!(OpArg::<Eval<'_>>::into_raw(layers.end - 1), 35);
}

fn collect_ops<'a>(stmts: &'a [Stmt], out: &mut Vec<&'a Stmt>) {
    for stmt in stmts {
        match stmt {
            Stmt::Empty { .. } => {}
            Stmt::Op { .. } => out.push(stmt),
            Stmt::Fold { body, .. } => collect_ops(body, out),
            Stmt::Branch {
                then_body,
                else_body,
                ..
            } => {
                collect_ops(then_body, out);
                collect_ops(else_body, out);
            }
        }
    }
}

/// `Quote` emits canonical v1 `ScheduleIr` for `Empty`, unified tiled `Transfer`,
/// inferred-axis `Fold`, and `Branch`, with typed `Param`s and automatic `aliases`.
#[test]
fn quote_emits_clean_v1_ir_for_unified_transfer_and_control_flow() {
    let mut quote = Quote::new("test::unified_transfer", 1);
    let src = quote.input::<RowsHbm>();
    let rot_low = quote.input::<RotHbm>();
    let rot_high = quote.input::<RotHbm>();
    let dst = quote.empty::<RowsHbm>();
    let rows = Range::<Row>::symbolic();
    let tiles = rows.tiled::<64>();

    let out = quote.branch(
        rows,
        64,
        dst,
        |s, acc| {
            let loaded = s.op(Transfer::<TileDm64, Tdma>::new(), (&src, tiles.end - 1));
            let rotated = s.op(
                Rotary::<TestWidth>::new(),
                (&loaded, &rot_low, &rot_high, tiles.end - 1),
            );
            s.op(
                Transfer::<RowsHbm, Tdma>::new(),
                (acc, tiles.end - 1, &rotated),
            )
        },
        |s, acc| {
            s.fold(tiles, acc, |inner, t, buf| {
                let loaded = inner.op(Transfer::<TileDm64, Tdma>::new(), (&src, t));
                inner.op(Transfer::<RowsHbm, Tdma>::new(), (buf, t, &loaded))
            })
        },
    );
    let ir = quote.finish(out);

    assert_eq!(ir.schema_version, 1);
    let json = serde_json::to_string(&ir).expect("serialize v1 ScheduleIr");
    let round_trip: ScheduleIr = serde_json::from_str(&json).expect("deserialize v1 ScheduleIr");
    assert_eq!(round_trip, ir);

    let [
        Stmt::Empty { .. },
        Stmt::Branch {
            then_body,
            else_body,
            ..
        },
    ] = ir.body.as_slice()
    else {
        panic!("expected Empty then Branch");
    };

    let expected_end = Arg::Idx {
        index: IdxExpr::End {
            axis: "Row".to_owned(),
            off: -1,
        },
    };
    let [load, rot, store] = then_body.as_slice() else {
        panic!("expected 3 ops in then_body");
    };
    let Stmt::Op {
        id: load_id,
        op: load_op,
        args: load_args,
        aliases: load_aliases,
        ..
    } = load
    else {
        panic!("expected Op for load");
    };
    assert_eq!(*load_id, OpId(0));
    assert_eq!(load_op, "Transfer");
    assert!(load_args.contains(&expected_end));
    assert!(load_aliases.is_empty());

    let Stmt::Op {
        id: rot_id,
        op: rot_op,
        params: rot_params,
        aliases: rot_aliases,
        ..
    } = rot
    else {
        panic!("expected Op for rotary");
    };
    assert_eq!(*rot_id, OpId(1));
    assert_eq!(rot_op, "Rotary");
    assert_eq!(
        rot_params,
        &vec![
            Param::Axis {
                axis: AxisSpec {
                    symbol: "TestWidth".to_owned(),
                    size: 128,
                },
            },
            Param::Axis {
                axis: AxisSpec {
                    symbol: "TestWidth".to_owned(),
                    size: 128,
                },
            },
        ]
    );
    assert!(rot_aliases.is_empty());

    let Stmt::Op {
        id: store_id,
        op: store_op,
        args: store_args,
        aliases: store_aliases,
        ..
    } = store
    else {
        panic!("expected Op for store");
    };
    assert_eq!(*store_id, OpId(2));
    assert_eq!(store_op, "Transfer");
    assert!(store_args.contains(&expected_end));
    assert_eq!(store_aliases, &vec![[0, 0]]);

    let [
        Stmt::Fold {
            axis, tile, body, ..
        },
    ] = else_body.as_slice()
    else {
        panic!("expected Fold in else_body");
    };
    assert_eq!(axis, "Row");
    assert_eq!(*tile, Some(64));
    assert_eq!(body.len(), 2);

    let recipe_ir = quote_qwen3_8b::<5>();
    assert_eq!(recipe_ir.schema_version, 1);
    let manual_ir = furiosa_opt_models::models::qwen3::quote_manual_qwen3_8b::<5>();
    assert_eq!(manual_ir.schema_version, 1);

    let mut ops = Vec::new();
    collect_ops(&recipe_ir.body, &mut ops);
    assert_eq!(ops.len(), 78);
    let mut scatter_count = 0usize;
    let mut store_alias_count = 0usize;
    for (idx, stmt) in ops.iter().enumerate() {
        let Stmt::Op {
            id, op, aliases, ..
        } = stmt
        else {
            unreachable!();
        };
        assert_eq!(*id, OpId(idx), "OpIds must be contiguous preorder indices");
        assert_ne!(op, "Reshape");
        assert_ne!(op, "TileLoad");
        assert_ne!(op, "TileStore");
        if op == "Scatter" {
            assert_eq!(aliases, &vec![[0, 0]]);
            scatter_count += 1;
        }
        if op == "Transfer" && aliases == &vec![[0, 0]] {
            store_alias_count += 1;
        }
    }
    assert_eq!(scatter_count, 1);
    assert_eq!(store_alias_count, 5);

    let mut manual_ops = Vec::new();
    collect_ops(&manual_ir.body, &mut manual_ops);
    assert!(manual_ops.len() > ops.len());
    for (idx, stmt) in manual_ops.iter().enumerate() {
        let Stmt::Op { id, op, .. } = stmt else {
            unreachable!();
        };
        assert_eq!(*id, OpId(idx), "OpIds must be contiguous preorder indices");
        assert_ne!(op, "Reshape");
        assert_ne!(op, "TileLoad");
        assert_ne!(op, "TileStore");
    }
}

#[test]
fn quote_qwen3_serializes_json() {
    let recipe = quote_qwen3_8b::<5>();
    let manual = furiosa_opt_models::models::qwen3::quote_manual_qwen3_8b::<5>();
    let recipe_json = serde_json::to_string(&recipe).unwrap();
    let manual_json = serde_json::to_string(&manual).unwrap();
    assert!(!recipe_json.is_empty());
    assert!(!manual_json.is_empty());
}
