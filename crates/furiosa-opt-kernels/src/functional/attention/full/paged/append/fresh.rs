use super::*;
use crate::primitives::contract::Nest;
use crate::primitives::contramap::Columns;

use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Contract, Map, Transport, contract, contramap, map};

pub(crate) type ValueSlice<KvHeads, Head> = m![KvHeads % 4, Head / 16, Cache / 16];

/// One panel's values staged one 16 × 16 tile per slice.
pub(crate) type Staged<KvHeads, Head> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, m![Cache % 16, Head % 16]>;

/// Where a panel's keys wait in data memory before their switch into the register file.
pub(crate) type KeyStage<KvHeads> = m![KvHeads % 4, Cache / 8 % 8, Cache / 64, Cache / 2 % 4];
type ValueStage<KvHeads> = m![KvHeads % 4, Cache % 16 / 2, Cache / 16];

pub(crate) type Keys<KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![Cache % 8],
    m![
        Head % 32 / 16,
        Cache / 8 % 8,
        Cache / 64,
        Head / 32,
        Head % 16
    ],
>;

pub(crate) type Values<KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![Head % 8],
    m![Head % 16 / 8, Head / 16, Cache],
>;

/// The slices a panel's switched keys occupy, the layout their register-file fill reads.
pub(crate) type Switched<KvHeads, Head> = m![KvHeads % 4, Cache / 8 % 8, Cache / 64, Head / 32];

/// One panel's staged keys switched into the slices their fills read.
type SwitchPanel<Head> = Packets<
    m![Cache % 2, Head % 32 / 16, Cache / 2 % 4],
    m![Head % 16],
    m![Head % 16],
    m![Cache % 2, Head / 16],
    m![Head % 16],
>;

const SWITCH_PANEL: SwitchConfig = SwitchConfig::InterTranspose {
    slice1: 4,
    slice0: 1,
    time0: 2,
};

/// Each slice's 16 x 16 value tile transposed.
type TransposeTile<Head> = Columns<bf16, m![1], m![Head % 16], m![Cache % 16]>;

/// Fills the register file with one panel's keys from HBM.
pub(crate) fn load_keys<KvHeads: AxisName, Groups: AxisName, Head: AxisName, K: M>(
    context: &mut Device,
    keys: HbmTensorView<'_, bf16, Chip, K>,
) -> Keys<KvHeads, Groups, Head> {
    let keys = contramap::<
        DmTensor<bf16, Chip, Cluster<KvHeads>, KeyStage<KvHeads>, m![Cache % 2, Head]>,
        { Transport::Tdma },
        (),
        _,
    >(context, keys);
    fill_keys::<Groups, Head, _, _>(context, keys.view())
}

/// Fills the register file with one panel's keys already staged in data memory.
pub(crate) fn fill_keys<Groups: AxisName, Head: AxisName, KvHeads: AxisName, E: M>(
    context: &mut Device,
    keys: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, KeyStage<KvHeads>, E>,
) -> Keys<KvHeads, Groups, Head> {
    let keys: DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        Switched<KvHeads, Head>,
        m![Cache % 8, Head % 32],
    > = contramap::<DmTensor<_, _, _, _, _>, { Transport::Switch(Tu::Main) }, SwitchPanel<Head>, _>(
        &mut *context,
        (keys, SWITCH_PANEL),
    );
    register_keys::<Groups, _, _, _>(context, keys.view())
}

/// Switches one panel's staged keys into `output`, where their fills read them.
pub(crate) fn switch_keys<KvHeads: AxisName, Head: AxisName, E: M, O: M>(
    context: &mut Device,
    keys: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, KeyStage<KvHeads>, E>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster<KvHeads>, Switched<KvHeads, Head>, O>,
) {
    contramap::<
        DmTensor<bf16, Chip, Cluster<KvHeads>, Switched<KvHeads, Head>, m![1]>,
        { Transport::Switch(Tu::Main) },
        SwitchPanel<Head>,
        _,
    >(context, (keys, SWITCH_PANEL, output));
}

/// Fills the register file with one panel's switched keys.
pub(crate) fn register_keys<Groups: AxisName, KvHeads: AxisName, Head: AxisName, E: M>(
    context: &mut Device,
    keys: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Switched<KvHeads, Head>, E>,
) -> Keys<KvHeads, Groups, Head> {
    contramap::<
        TrfTensor<_, _, _, _, _, _>,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![
                Cache % 8,
                Head % 32 / 16,
                Cache / 8 % 8,
                Cache / 64,
                Head / 32
            ],
            m![Head % 16],
            m![Head % 16],
            m![Cache % 8, Head % 32 / 16],
            m![Head % 16],
        >,
        _,
    >(
        context,
        (
            keys,
            SwitchConfig::Broadcast01 {
                slice1: 8,
                slice0: 8,
                time0: 1,
            },
        ),
    )
}

/// Scaled scores of one 128-key panel in F32, written into `output`, a panel or a tile of a wider
/// row: a softmax rounds only its probabilities.
pub(crate) fn fresh_scores<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Q: M, E: M>(
    context: &mut Device,
    attention: &Attention<KvHeads, Groups, Head>,
    projected: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
    key: &Keys<KvHeads, Groups, Head>,
    output: DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
) {
    type Tiles = m![Rows % 8 / 2, Cache / 8 % 8];
    contract(
        context,
        Contract::<
            DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ Tiles }, Head / 16, Rows % 2],
                    m![Head % 16],
                    m![Head % 16],
                    m![{ Tiles }, Head / 16],
                    m![Rows % 2, Head % 16],
                >,
                Packets<m![{ Tiles }, Head / 16, Cache / 64], m![Rows % 2, Head % 16]>,
                Packets<m![{ Tiles }, Cache / 64], m![Rows % 2]>,
                Packets<m![{ Tiles }, Cache / 64, Rows % 2], m![Cache % 8]>,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain().narrow().mul(attention.scale).widen()
        }),
        (projected, key, output),
    );
}

/// Fills the register file with one panel's values from HBM.
pub(crate) fn load_values<KvHeads: AxisName, Groups: AxisName, Head: AxisName, V: M>(
    context: &mut Device,
    values: HbmTensorView<'_, bf16, Chip, V>,
) -> Values<KvHeads, Groups, Head> {
    let mut staged = Staged::<KvHeads, Head>::new();
    stage_values(context, values, staged.view_mut());
    fill_values::<Groups, _, _, _>(context, staged.view())
}

/// One panel's values from HBM, repartitioned one 16 × 16 tile per slice into `output`.
pub(crate) fn stage_values<KvHeads: AxisName, Head: AxisName, V: M, O: M>(
    context: &mut Device,
    values: HbmTensorView<'_, bf16, Chip, V>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, O>,
) {
    let values = contramap::<
        DmTensor<bf16, Chip, Cluster<KvHeads>, ValueStage<KvHeads>, m![Cache % 2, Head]>,
        { Transport::Tdma },
        (),
        _,
    >(context, values);
    contramap::<
        DmTensor<_, _, _, ValueSlice<KvHeads, Head>, m![1]>,
        { Transport::Switch(Tu::Main) },
        Packets<
            m![Cache % 2, Cache % 16 / 2],
            m![Head % 16],
            m![Head % 16],
            m![Cache % 2, Head / 16],
            m![Head % 16],
        >,
        _,
    >(
        &mut *context,
        (
            values.view(),
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 8,
                time0: 1,
            },
            output,
        ),
    );
}

/// Restages one panel's values from HBM into `output` with every row past `last` zero.
pub(crate) fn stage_cut<KvHeads: AxisName, Head: AxisName, V: M, O: M>(
    context: &mut Device,
    (values, (causal, last)): (HbmTensorView<'_, bf16, Chip, V>, (&Causal, usize)),
    output: DmTensorViewMut<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, O>,
) {
    let zeroed = cut::<KvHeads, Head, _>(&mut *context, values, (causal, last));
    stage_values(context, zeroed.view(), output);
}

/// Transposes each slice's 16 × 16 value tile into `output`, where the fills read it.
pub(crate) fn transpose_values<KvHeads: AxisName, Head: AxisName, E: M, O: M>(
    context: &mut Device,
    values: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, E>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, O>,
) {
    contramap::<DmTensor<_, _, _, _, m![1]>, { Transport::Te(Tu::Main) }, TransposeTile<Head>, _>(
        context,
        (values, output),
    );
}

/// Fills the register file with one panel's transposed values.
pub(crate) fn register_values<Groups: AxisName, KvHeads: AxisName, Head: AxisName, E: M>(
    context: &mut Device,
    values: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, E>,
) -> Values<KvHeads, Groups, Head> {
    contramap::<
        TrfTensor<_, _, _, _, _, _>,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![Head % 8, Head % 16 / 8, Head / 16, Cache / 16],
            m![Cache % 16],
            m![Cache % 16],
            m![Head % 8, Head % 16 / 8],
            m![Cache % 16],
        >,
        _,
    >(
        context,
        (
            values,
            SwitchConfig::Broadcast01 {
                slice1: 8,
                slice0: 8,
                time0: 1,
            },
        ),
    )
}

/// Fills the register file with one panel's values, repartitioned one 16 × 16 tile per slice.
pub(crate) fn fill_values<Groups: AxisName, KvHeads: AxisName, Head: AxisName, E: M>(
    context: &mut Device,
    values: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, ValueSlice<KvHeads, Head>, E>,
) -> Values<KvHeads, Groups, Head> {
    let values: DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        ValueSlice<KvHeads, Head>,
        m![Head % 16, Cache % 16],
    > = contramap::<DmTensor<_, _, _, _, _>, { Transport::Te(Tu::Main) }, TransposeTile<Head>, _>(
        &mut *context,
        values,
    );
    register_values::<Groups, _, _, _>(context, values.view())
}

/// One panel's values in HBM with every row past `last` zero: row `last` of the causal tile marks
/// the keys past it.
pub(crate) fn cut<KvHeads: AxisName, Head: AxisName, V: M>(
    context: &mut Device,
    values: HbmTensorView<'_, bf16, Chip, V>,
    (causal, last): (&Causal, usize),
) -> HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]> {
    let tokens =
        contramap::<history::Tokens<KvHeads, Head>, { Transport::Tdma }, (), _>(context, values);
    // SAFETY: the two row axes have the same contiguous 128-element order.
    let past = contramap::<
        DmTensor<i8, Chip, Cluster<KvHeads>, history::DmSlices<KvHeads>, m![Cache % Block]>,
        { Transport::Tdma },
        (),
        _,
    >(
        context,
        unsafe { causal.view().reshape::<Chip, m![Rows, Cache]>() }
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Cache]>(last),
    );
    let distance: history::Distance<KvHeads> = map(
        &mut *context,
        Map::<DmTensor<i32, _, _, _, _>, Packets<m![Cache % Block / 8], m![Cache % 8]>>::words(
            |x| x.sub_sat(1i32),
        ),
        past.view(),
    );
    let ended = history::end::<Head, _>(context, &distance);
    history::zero(context, &tokens, &ended)
}
